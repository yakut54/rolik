"""Видео-вставки: клип декодируется один раз и живёт в памяти сжатым.

Кадры хранятся JPEG-байтами при половинной (30 fps) частоте источника:
два клипа целиком занимают десятки мегабайт вместо гигабайт сырых массивов,
а декодирование нужного кадра стоит миллисекунды и в рендере незаметно.

Замедление делается не выбрасыванием кадров, а смешиванием соседних:
кадр запрашивается в непрерывном времени источника, и его дробная часть
становится весом микширования — даже 2.4-кратный slow-mo остаётся плавным.
"""
import io
import re
import subprocess

from PIL import Image

from .common import ffmpeg

_cache = {}          # путь → (fps, w, h, [jpeg-байты])
STORE_FPS = 30       # частота хранения: с запасом для любого slow-mo


def _probe(path):
    """Размер и fps из служебного вывода ffmpeg (отдельного ffprobe в комплекте нет).

    -nostdin обязателен: под скриптом ffmpeg пытается читать родительский stdin,
    который не даёт EOF, и повисает на нём вместо выхода."""
    p = subprocess.run([ffmpeg(), "-hide_banner", "-nostdin", "-i", path],
                       capture_output=True)
    info = p.stderr.decode("utf-8", "replace")
    # Размеры видео всегда двузначные и больше: 720x1280, 1920x1080.
    # Обычный (\d+)x(\d+) ловит не размер, а fourcc-кодек «avc1 / 0x31647661»
    # (там «0x31»), и клип «прочитывается» размером 0×31.
    video = re.search(r"Video:.*?(\d{2,5})x(\d{2,5}).*?([\d.]+) fps", info)
    if not video:
        raise RuntimeError(f"не удалось прочитать видео: {path}\n{info[-600:]}")
    return int(video.group(1)), int(video.group(2)), float(video.group(3))


def load(path):
    if path in _cache:
        return _cache[path]
    w, h, _src_fps = _probe(path)
    # "-" вместо "pipe:1": Windows-сборка ffmpeg понимает дефис безотказно.
    # capture_output (communicate) выгребает кадры и ошибки параллельно —
    # иначе stderr забивает трубу и оба процесса ждут друг друга вечно.
    cmd = [ffmpeg(), "-hide_banner", "-nostdin", "-loglevel", "error", "-i", path,
           "-vf", f"fps={STORE_FPS}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"клип не декодировался: {path}\n"
                           f"{p.stderr.decode('utf-8', 'replace').strip()[-600:]}")
    buf = w * h * 3
    if not p.stdout or len(p.stdout) % buf:
        raise RuntimeError(f"клип прочитан не целиком: {path} "
                           f"({len(p.stdout)} байт, кадр {buf})")
    frames = []
    for i in range(0, len(p.stdout), buf):
        jpg = io.BytesIO()
        Image.frombytes("RGB", (w, h), p.stdout[i:i + buf]).save(jpg, "JPEG", quality=88)
        frames.append(jpg.getvalue())
    _cache[path] = (STORE_FPS, w, h, frames)
    return _cache[path]


def frame(clip, t):
    """Кадр клипа на момент t (с): соседние кадры смешиваются по дробной части."""
    fps, w, h, frames = clip
    if t <= 0:
        return Image.open(io.BytesIO(frames[0]))
    if t >= (len(frames) - 1) / fps:
        return Image.open(io.BytesIO(frames[-1]))
    x = t * fps
    i = int(x)
    a = Image.open(io.BytesIO(frames[i]))
    b = Image.open(io.BytesIO(frames[i + 1]))
    return Image.blend(a, b, x - i)
