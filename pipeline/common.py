"""Общее для всех этапов: пути, ffmpeg, шрифты, текст, фото, математика движения."""
import math
import os
import re
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "assets")
BUILD = os.path.join(ROOT, "build")
DIST = os.path.join(ROOT, "dist")

# Bahnschrift — системный шрифт Windows в стиле DIN; копия лежит в проекте,
# чтобы сборка не зависела от папки C:\Windows\Fonts.
FONT_FILE = os.path.join(ASSETS, "fonts", "bahnschrift.ttf")
FONTS = {"display": 700, "bold": 600, "regular": 400}

GOLD = (255, 210, 0)
ACCENT = (232, 186, 64)     # сцены: приглушённый латунный; концовка остаётся на GOLD
WHITE = (245, 248, 252)
INK = (226, 233, 242)
MUTED = (190, 200, 216)

_ffmpeg = None


def ffmpeg():
    global _ffmpeg
    if _ffmpeg is None:
        import imageio_ffmpeg
        _ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    return _ffmpeg


def run(cmd, stdin=None):
    """Запускает процесс; при ошибке поднимает исключение с хвостом его вывода вместо тихого кода возврата."""
    p = subprocess.run(cmd, input=stdin, capture_output=True)
    if p.returncode != 0:
        tail = p.stderr.decode("utf-8", "replace").strip()[-1800:]
        raise RuntimeError(f"process failed ({p.returncode}): {os.path.basename(cmd[0])}\n{tail}")
    return p


# ---------------------------------------------------------------- математика

def clamp01(x):
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def ease_out(u):
    u = clamp01(u)
    return 1 - (1 - u) ** 3


# ---------------------------------------------------------------- текст

_fonts = {}


def font(kind, size):
    key = (kind, int(size))
    if key not in _fonts:
        f = ImageFont.truetype(FONT_FILE, key[1])
        f.set_variation_by_axes([FONTS[kind], 100])  # вес, ширина
        _fonts[key] = f
    return _fonts[key]


def text_width(fnt, text, tracking=0.0):
    return fnt.getlength(text) + tracking * max(len(text) - 1, 0)


DANGLE = {"в", "и", "с", "к", "у", "о", "а", "на", "от", "до", "за", "по",
          "из", "не", "у", "же", "бы", "для", "при", "про", "над", "под"}


def wrap(text, fnt, max_width, tracking=0.0):
    """Перенос по словам; «\\n» в тексте — обязательный перенос.
    Неразрывный пробел (\\u00A0) склеивает слова: «ШОССЕЙНАЯ,\\u00A029» не разорвёт строку.
    Правило русской типографики: строка не кончается предлогом или союзом —
    «в», «и», «от» уезжают вниз вместе со следующим словом."""
    lines = []
    for para in text.split("\n"):
        cur = ""
        for word in (w for w in re.split(r"[ \t]+", para) if w):
            trial = f"{cur} {word}".strip()
            if not cur or text_width(fnt, trial, tracking) <= max_width:
                cur = trial
            else:
                lines.append(cur)
                cur = word
        if cur:
            lines.append(cur)
    i = 0
    while i < len(lines) - 1:                        # висячий предлог — вниз к своему слову
        w = lines[i].rstrip().split(" ")
        if not w or not w[-1]:
            i += 1
            continue
        last = w[-1].lower().strip(",.;:!?")
        if last in DANGLE:                           # «в», «и», «от» не кончают строку
            if len(w) > 1:
                lines[i] = " ".join(w[:-1])
                lines[i + 1] = w[-1] + " " + lines[i + 1]
            else:
                lines.pop(i)                         # предлог один на строке — строка схлопывается
                lines[i] = w[0] + " " + lines[i]
            continue                                 # строка могла закончиться новым висяком
        if last == "·":                              # точка-разделитель на краю строки не нужна:
            if len(w) > 1:                           # разрыв строки сам разделяет элементы
                lines[i] = " ".join(w[:-1])
            else:
                lines.pop(i)
            continue
        i += 1
    for j in range(len(lines)):                      # …и не начинает строку: «· HOWO» → «HOWO»
        w = lines[j].split(" ")
        if w and w[0] == "·":
            lines[j] = " ".join(w[1:])
    return [ln for ln in lines if ln.strip()]


def text_layer(lines, kind, size, color, line_h=None, tracking=0.0, align="center"):
    """RGBA-слой ровно по чернильным границам текста, без полей."""
    fnt = font(kind, size)
    lh = line_h or round(size * 1.18)
    w = int(math.ceil(max(text_width(fnt, ln, tracking) for ln in lines))) + 8
    h = lh * (len(lines) - 1) + size * 2 + 8
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    for i, line in enumerate(lines):
        lw = text_width(fnt, line, tracking)
        x = (w - lw) / 2 if align == "center" else 4.0
        y = 4 + i * lh
        if tracking:
            for ch in line:
                draw.text((x, y), ch, font=fnt, fill=255)
                x += fnt.getlength(ch) + tracking
        else:
            draw.text((x, y), line, font=fnt, fill=255)
    mask = mask.crop(mask.getbbox())
    if len(color) == 4 and color[3] < 255:      # полупрозрачный текст: альфа умножается на маску
        mask = mask.point(lambda v: v * color[3] // 255)
    layer = Image.new("RGBA", mask.size, (*color[:3], 255))
    layer.putalpha(mask)
    return layer


class Layer:
    """Готовый элемент кадра; при анимации меняются только прозрачность и сдвиг по вертикали."""

    def __init__(self, img, x, y):
        self.rgb = img.convert("RGB")
        self.alpha = np.asarray(img.getchannel("A"))
        self.x, self.y = int(round(x)), int(round(y))

    @property
    def width(self):
        return self.rgb.size[0]

    @property
    def height(self):
        return self.rgb.size[1]


def blit(frame, layer, opacity=1.0, dy=0, dx=0):
    if opacity <= 0.004:
        return
    if opacity >= 0.996:
        mask = Image.fromarray(layer.alpha)
    else:
        mask = Image.fromarray((np.arange(256) * opacity).astype(np.uint8)[layer.alpha])
    frame.paste(layer.rgb, (layer.x + int(round(dx)), layer.y + int(round(dy))), mask)


# ---------------------------------------------------------------- фото

def grade(img):
    """Мягкая цветокоррекция: вытягиваем средний тон, чуть контраста, бережём света."""
    a = np.asarray(img, dtype=np.float32) / 255.0
    lum = a[..., 0] * 0.2126 + a[..., 1] * 0.7152 + a[..., 2] * 0.0722
    a *= float(np.clip(0.40 / max(float(np.median(lum)), 0.08), 0.9, 1.22))
    a = 0.5 + (a - 0.5) * 1.06
    a = np.where(a > 0.80, 0.80 + (a - 0.80) * 0.72, a)
    lum = a[..., 0] * 0.2126 + a[..., 1] * 0.7152 + a[..., 2] * 0.0722
    a = lum[..., None] + (a - lum[..., None]) * 1.06
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))


def load_photo(path, aspect, out_w, center=None):
    """Кадрирует фото под окно (aspect = ширина/высота) вокруг точки center и готовит в ширину out_w."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    cw = min(w, h * aspect)
    ch = cw / aspect
    cx, cy = center if center else (0.5, 0.5)
    x0 = min(max(cx * w - cw / 2, 0.0), w - cw)
    y0 = min(max(cy * h - ch / 2, 0.0), h - ch)
    out_h = int(round(out_w / aspect))
    img = img.resize((out_w, out_h), Image.Resampling.LANCZOS, box=(x0, y0, x0 + cw, y0 + ch))
    return grade(img).filter(ImageFilter.UnsharpMask(radius=1.4, percent=55, threshold=3))
