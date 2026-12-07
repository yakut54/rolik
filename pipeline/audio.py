"""Звук: голос, музыкальная подложка (приседает под голос), переходы — и мастеринг.

Громкость приводится к стандарту соцсетей (−14 LUFS, пик не выше −1.5 dBTP):
линейное усиление по замеру + быстрый лимитер с 4-кратной передискретизацией,
чтобы держать именно истинный пик, а не выборочный.
"""
import json
import os

import numpy as np
import soundfile as sf

from .common import ROOT, ffmpeg, run
from .voice import SR

VOICE_RMS_DB = -20.0   # рабочий уровень голоса (см. voice.TARGET_RMS_DB)
FRAME = 0.01           # шаг огибающей для приседания, с


def _length(tl):
    """Длина звукового ряда в отсчётах — на кадр длиннее видео.
    Когда таймлайн округляет длину вверх, видео длиннее total, и -shortest
    в кодировщике отрезает его последний кадр."""
    return int(round((tl.frames + 1) / tl.fps * SR))


def _decode(path):
    raw = run([ffmpeg(), "-v", "error", "-i", path, "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"]).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).copy()


def _fade_edges(x, fade_in, fade_out):
    a, b = int(fade_in * SR), int(fade_out * SR)
    x[:a] *= np.linspace(0, 1, a, dtype=np.float32)[:, None]
    x[-b:] *= np.linspace(1, 0, b, dtype=np.float32)[:, None]
    return x


def duck_curve(voice, depth_db, hold=0.35, release=0.40):
    """Коэффициент усиления музыки (по кадрам FRAME): под голосом тише на depth_db,
    с удержанием после фразы — музыка распускается мягко, без «качания» между словами."""
    k = int(FRAME * SR)
    level = np.abs(voice[: len(voice) // k * k]).reshape(-1, k).max(axis=1)
    active = level[level > 1e-4]
    a = np.clip(level / max(float(np.percentile(active, 90)), 1e-6), 0, 1) if len(active) else np.zeros(len(level))
    up, down = np.exp(-FRAME / 0.015), np.exp(-FRAME / release)
    cur, last, out = 0.0, -10 ** 9, np.zeros(len(a), np.float32)
    for i, x in enumerate(a):
        if x > cur:
            cur, last = up * cur + (1 - up) * x, i
        elif i - last > int(hold / FRAME):
            cur = down * cur + (1 - down) * x
        out[i] = cur
    return 10 ** (-depth_db * out / 20).astype(np.float32)


def _band_noise(n, lo, hi, rng):
    x = rng.normal(0, 1, n).astype(np.float32)
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / SR)
    spec[(f < lo) | (f > hi)] = 0
    y = np.fft.irfft(spec, n).astype(np.float32)
    return y / (np.abs(y).max() + 1e-9)


def _impact():
    """Удар для телефонного динамика: не только низ (его телефон не воспроизводит),
    но и тело 200–1500 Гц и короткий щелчок."""
    n, rng = int(0.90 * SR), np.random.default_rng(23)
    t = np.linspace(0, n / SR, n, dtype=np.float32)
    sub = np.sin(2 * np.pi * np.cumsum(45 + 75 * np.exp(-12 * t)) / SR) * np.exp(-5 * t)
    body = _band_noise(n, 200, 1500, rng) * np.exp(-14 * t)
    snap = _band_noise(n, 1500, 6000, rng) * np.exp(-40 * t)
    x = sub + 0.5 * body + 0.35 * snap
    return (x / (np.abs(x).max() + 1e-9)).astype(np.float32)


def _riser():
    n = int(1.30 * SR)
    u = np.linspace(0, 1, n, dtype=np.float32)
    return _band_noise(n, 800, 8000, np.random.default_rng(5)) * u ** 2.5


def sfx_track(tl):
    """Переходы: удар на старте и подъём с ударом в концовку.
    Между сценами звука нет — склейки ведёт сама музыка (они попадают в её восьмые)."""
    bus = np.zeros(_length(tl), np.float32)

    def add(sig, at, gain_db):
        p = int(at * SR)
        if 0 <= p < len(bus):
            bus[p:p + len(sig)] += sig[: len(bus) - p] * 10 ** (gain_db / 20)

    add(_impact(), 0.02, -10)
    add(_riser(), tl.endcard_start - 1.30, -24)
    add(_impact(), tl.endcard_start, -9)
    return bus


def _measure(path):
    p = run([ffmpeg(), "-hide_banner", "-nostats", "-i", path, "-af", "loudnorm=print_format=json", "-f", "null", "-"])
    text = p.stderr.decode("utf-8", "replace")
    m, _ = json.JSONDecoder().raw_decode(text, text.rfind("{"))   # после JSON есть служебный текст
    return float(m["input_i"]), float(m["input_tp"]), float(m["input_lra"])


def _master(src, dest, lufs, true_peak):
    """Линейное усиление до целевой громкости + быстрый лимитер истинного пика.

    Сырая речь держит пик на ~18 дБ выше громкости, норматив позволяет ~12 дБ,
    так что пики неизбежно срезаются. Быстрый лимитер (1 мс / 15 мс) режет только
    сами пики и оставляет макродинамику голоса; медленный или компрессор давил бы
    каждый слог. Усиление корректируется повторным замером.
    """
    limit = 10 ** ((true_peak - 0.5) / 20)   # запас 0.5 дБ: выборочный пик → истинный + кодек AAC
    # latency=1 компенсирует упреждение лимитера (1 мс): без него весь звук отстаёт от кадра.
    limiter = ("aresample=192000,alimiter=limit={:.4f}:attack=1:release=15:level=0:latency=1,"
               "aresample={}").format(limit, SR)
    gain = lufs - _measure(src)[0]
    for _ in range(3):
        run([ffmpeg(), "-y", "-v", "error", "-i", src, "-af", f"volume={gain:.2f}dB,{limiter}", "-c:a", "pcm_s24le", dest])
        rest = lufs - _measure(dest)[0]
        if abs(rest) <= 0.1:
            break
        gain += rest


def mixdown(cfg, lines, tl, dest):
    """Сводит голос, музыку и переходы в один мастер-файл и возвращает путь к нему."""
    music_cfg = cfg["music"]
    n = _length(tl)
    voice = np.zeros(n, np.float32)
    for y, s in zip(lines, tl.scenes):
        p = int(round(s["voice_at"] * SR))
        voice[p:p + len(y)] += y

    music = _decode(os.path.join(ROOT, music_cfg["file"]))
    if len(music) < n:
        music = np.concatenate([music, np.zeros((n - len(music), 2), np.float32)])
    music = music[:n]
    bed_db = VOICE_RMS_DB + music_cfg["level_db"]
    music *= 10 ** (bed_db / 20) / (np.sqrt(np.mean(music ** 2)) + 1e-9)
    duck = np.repeat(duck_curve(voice, music_cfg["duck_db"]), int(FRAME * SR))
    duck = np.pad(duck, (0, n - len(duck)), mode="edge")[:n]
    music = _fade_edges(music, 0.3, 1.6) * duck[:, None]

    sfx = sfx_track(tl) if music_cfg["sfx"] else np.zeros(n, np.float32)
    mix = music + np.column_stack([voice, voice]) + np.column_stack([sfx, sfx])

    voiced = duck < 10 ** (-music_cfg["duck_db"] * 0.6 / 20)
    to_db = lambda x: 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)
    print(f"    голос под речью: {to_db(voice[voiced]):.1f} dBFS, музыка под речью: {to_db(music[voiced][:, 0]):.1f} dBFS "
          f"(голос выше на {to_db(voice[voiced]) - to_db(music[voiced][:, 0]):.1f} дБ)")

    raw = dest[:-4] + "_raw.wav"
    sf.write(raw, mix.astype(np.float32), SR, subtype="FLOAT")
    _master(raw, dest, cfg["output"]["lufs"], cfg["output"]["true_peak"])
    os.remove(raw)
    return dest


def verify(path, out_cfg):
    """Замер готового файла: громкость, истинный пик, диапазон."""
    i, tp, lra = _measure(path)
    ok = abs(i - out_cfg["lufs"]) <= 0.5 and tp <= out_cfg["true_peak"] + 0.3
    print(f"    замер: {i:.1f} LUFS (цель {out_cfg['lufs']}), истинный пик {tp:.1f} dBTP, диапазон {lra:.1f} LU"
          f"{'  — ок' if ok else '  — ВНЕ ДОПУСКА'}")
    return ok
