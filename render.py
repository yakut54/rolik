"""Сборка рекламного ролика: озвучка → таймлайн → кадры → сведение → файл.

    py render.py            оба формата → dist/
    py render.py h          только 16:9 (v — только 9:16)
    py render.py --stills   кадры-превью каждой сцены → build/stills/
"""
import json
import os
import subprocess
import sys
import time

from pipeline import audio, voice
from pipeline.common import BUILD, DIST, ROOT, ffmpeg
from pipeline.compose import Layout
from pipeline.timeline import build as build_timeline

FORMATS = {"h": "16x9", "v": "9x16"}


def load_config():
    with open(os.path.join(ROOT, "content.json"), encoding="utf-8") as f:
        return json.load(f)


def prepare(cfg):
    """Озвучка и таймлайн общие для обоих форматов — считаются один раз."""
    lines = [voice.voice_line(s["id"], s["voice"], cfg["voice"]) for s in cfg["scenes"]]
    return lines, build_timeline(cfg, lines)


def report(tl):
    for s in tl.scenes:
        print(f"  {s['scene']['id']:9s} {s['start']:6.2f} → {s['start'] + s['dur']:6.2f}  "
              f"(сцена {s['dur']:.2f} с, голос {s['voice_len']:.2f} с)")
    print(f"  концовка  {tl.endcard_start:6.2f} → {tl.total:6.2f}   всего {tl.total:.2f} с, {tl.frames} кадров")


def stills(cfg, lines, tl, keys):
    out = os.path.join(BUILD, "stills")
    for key in keys:
        for name, img in Layout(key, cfg, tl).stills():
            img.save(os.path.join(out, name), quality=90)
            print("  ", os.path.relpath(os.path.join(out, name), ROOT))


def render(cfg, lines, tl, key):
    out = os.path.join(DIST, f"futon_ad_{FORMATS[key]}.mp4")
    os.makedirs(DIST, exist_ok=True)
    layout, fps = Layout(key, cfg, tl), tl.fps
    mix = audio.mixdown(cfg, lines, tl, os.path.join(BUILD, "mix.wav"))
    # кадры идут в ffmpeg по конвейеру: единственное кодирование на весь ролик.
    # Цветовые метки задаёт фильтр: кодировщик берёт их из кадра и молча затирает опции -color_*.
    cmd = [ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{layout.W}x{layout.H}", "-r", str(fps), "-i", "pipe:0",
           "-i", mix,
           "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1,"
                  "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
           "-c:v", "libx264", "-preset", "slow", "-crf", str(cfg["output"]["crf"]), "-profile:v", "high",
           "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", "-movflags", "+faststart", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    try:
        for n in range(tl.frames):
            proc.stdin.write(layout.frame(n / fps).tobytes())
            if n % 150 == 0:
                print(f"\r    {key}: кадр {n}/{tl.frames}  {time.time() - t0:5.1f} с", end="", flush=True)
        proc.stdin.close()
    except BrokenPipeError:
        raise RuntimeError("ffmpeg оборвал приём кадров — см. его сообщение выше")
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg завершился с кодом {proc.returncode}")
    print(f"\r    {key}: {tl.frames} кадров за {time.time() - t0:.1f} с      ")
    audio.verify(out, cfg["output"])
    print("   →", os.path.relpath(out, ROOT))


def main(argv):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = load_config()
    keys = [a for a in argv if a in FORMATS] or list(FORMATS)
    lines, tl = prepare(cfg)
    print("Таймлайн:")
    report(tl)
    if "--stills" in argv:
        stills(cfg, lines, tl, keys)
        return
    for key in keys:
        print(f"Рендер {FORMATS[key]}:")
        render(cfg, lines, tl, key)


if __name__ == "__main__":
    main(sys.argv[1:])
