"""Озвучка: локальный Silero TTS (v5_ru, спикер aidar) — полностью офлайн.

Модель и models.yml уже лежат в кэше torch.hub, поэтому загрузчик никуда не
обращается по сети; путь до кэша подаётся в torch.hub явно (source="local").

Голос синтезируется в естественной высоте — без pitch-shift и time-stretch
(rubberband): именно они давали «растянутый» звук ранних версий. Темп задаётся
родным коэффициентом длительностей модели (voice.rate, см. prosody.py):
durs_rate < 1 удлиняет, > 1 ускоряет; высота и тембр не меняются.
Единственная правка интонации — вопрос (см. prosody.py): подъём подаётся
модели её же планом тона, а не обработкой звука.
Обработка — только эквализация (убрать гул, добавить разборчивости) и
выравнивание уровня; пики держит лимитер на мастере.

Сцена режется на предложения: каждое синтезируется отдельно, тишина по краям
срезается, между предложениями ставится ровная пауза — темп не «плывёт».
"""
import hashlib
import os
import re
import warnings

import numpy as np
import soundfile as sf
import torch

from . import prosody
from .common import BUILD, ffmpeg, run

SR = 48000
CACHE_REPO = "snakers4_silero-models_master"
# У silero ~75% энергии голоса ниже 500 Гц, а зона разборчивости 2–4 кГц на
# 24 дБ тише: на телефонном динамике такой голос звучит глухо. Срезаем гул,
# убираем бубнение в нижней середине, добавляем «присутствие».
VOICE_CHAIN = (
    "highpass=f=100,"
    "equalizer=f=320:width_type=h:width=160:g=-2,"
    "equalizer=f=3400:width_type=h:width=1800:g=3"
)
TARGET_RMS_DB = -20.0  # рабочий уровень голоса до мастеринга, дБFS

_model = None


def _load(v):
    global _model
    if _model is None:
        repo = os.path.join(torch.hub.get_dir(), CACHE_REPO)
        package = os.path.join(repo, "src", "silero", "model", f"{v['package']}.pt")
        if not (os.path.isfile(package) and os.path.isfile(os.path.join(repo, "hubconf.py"))):
            raise RuntimeError(
                f"Silero TTS не найден в кэше: {package}\n"
                "Без файла модели офлайн-синтез невозможен."
            )
        language = v["package"].rsplit("_", 1)[-1]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="TypedStorage is deprecated")  # шум из недр silero
            _model, _ = torch.hub.load(repo, model="silero_tts", source="local",
                                       language=language, speaker=v["package"])
    if v["speaker"] not in _model.speakers:
        raise RuntimeError(f"Спикер {v['speaker']!r} недоступен. Есть: {', '.join(_model.speakers)}")
    return _model


def _sentences(text):
    return [p for p in re.split(r"(?<=[.!?…])\s+", text.strip()) if p]


def _rate(v):
    """Темп речи из content.json: 1.0 — как читает модель, > 1 — быстрее.
    Битое или выходящее за разумные пределы значение должно останавливать сборку,
    а не молча давать невнятную речь."""
    try:
        rate = float(v.get("rate", 1.0))
    except (TypeError, ValueError):
        raise RuntimeError(f"voice.rate={v.get('rate')!r}: нужно число от 0.8 до 1.5")
    if not 0.8 <= rate <= 1.5:
        raise RuntimeError(f"voice.rate={rate}: допустимо от 0.8 до 1.5 (1.0 — темп модели)")
    return rate


def _synthesize(text, v):
    return prosody.speak(_load(v), text, v["speaker"], SR, _rate(v))


def _fade(y, n):
    n = min(n, len(y) // 2)
    if n > 0:
        y[:n] *= np.linspace(0, 1, n, dtype=np.float32)
        y[-n:] *= np.linspace(1, 0, n, dtype=np.float32)
    return y


def _trim(x, floor_db=-45.0, pre=0.04, post=0.12):
    """Срезает тишину по краям фразы, оставляя короткий запас; щелчки глушится фейдами."""
    k = int(0.01 * SR)
    env = np.convolve(np.abs(x), np.ones(k) / k, mode="same")
    idx = np.flatnonzero(env > env.max() * 10 ** (floor_db / 20))
    if not len(idx):
        return x
    y = x[max(idx[0] - int(pre * SR), 0): idx[-1] + int(post * SR)].copy()
    return _fade(y, int(0.006 * SR))


def _normalize(x, target_db):
    """Выравнивает фразы по громкости: за уровень берётся 80-й перцентиль RMS по кадрам 20 мс."""
    k = int(0.02 * SR)
    rms = np.sqrt(np.mean(x[: len(x) // k * k].reshape(-1, k) ** 2, axis=1) + 1e-12)
    ref = max(float(np.percentile(rms, 80)), 1e-6)
    return x * (10 ** (target_db / 20) / ref)


def _process(x):
    """Цепочка эквализации через ffmpeg (float на входе и выходе — без клиппинга)."""
    raw = run([ffmpeg(), "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0",
               "-af", VOICE_CHAIN, "-f", "f32le", "-"], stdin=x.astype(np.float32).tobytes()).stdout
    return np.frombuffer(raw, np.float32).copy()


def voice_line(scene_id, text, v):
    """Озвучивает фразу сцены (кэш в build/voice по тексту, спикеру, обработке и версии интонации)."""
    key = hashlib.md5("|".join((text, v["package"], v["speaker"], VOICE_CHAIN, str(v["pause"]),
                                f"rate{_rate(v)}", f"prosody{prosody.VERSION}")).encode("utf-8")).hexdigest()[:12]
    cache_dir = os.path.join(BUILD, "voice")
    os.makedirs(cache_dir, exist_ok=True)
    wav = os.path.join(cache_dir, f"{scene_id}_{key}.wav")
    if not os.path.exists(wav):
        model_pause = np.zeros(int(v["pause"] * SR), np.float32)
        parts = []
        for sentence in _sentences(text):
            parts += [_trim(_synthesize(sentence, v)), model_pause]
        y = _trim(np.concatenate(parts[:-1]))
        y = _normalize(_process(_normalize(y, TARGET_RMS_DB)), TARGET_RMS_DB)
        sf.write(wav, y, SR, subtype="PCM_16")
    y, _ = sf.read(wav, dtype="float32")
    return y


def build_voice_track(lines, at, total, dest):
    """Раскладывает фразы по таймлайну в один трек (моно float, длина ровно total)."""
    track = np.zeros(int(round(total * SR)), np.float32)
    for y, t in zip(lines, at):
        p = int(round(t * SR))
        track[p:p + len(y)] += y
    sf.write(dest, track, SR, subtype="FLOAT")
    return track
