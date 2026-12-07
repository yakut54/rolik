"""Композиция кадра для двух форматов: 16:9 и 9:16.

Правило одно: фотография живёт в своём окне, текст — на отдельной тёмной панели.
Они не пересекаются, поэтому заголовки читаются на любом снимке, и субтитры
не нужны: заголовок сцены и есть текст на экране.

Для вертикали учтены «опасные зоны» интерфейсов Reels / Shorts / VK Клипов
(верх ~250 px и низ ~480 px перекрываются кнопками) — весь текст внутри.
"""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .common import (ASSETS, GOLD, INK, MUTED, WHITE, Layer, blit, clamp01,
                     ease_out, font, load_photo, text_layer, text_width, wrap)

ZOOM = 1.08            # наезд камеры за сцену
XF = 0.45              # перекрёстное растворение фотографий, с
END_XF = 0.5           # растворение в концовку, с
TEXT_IN, TEXT_IN_DUR, TEXT_RISE = 0.10, 0.40, 40
TEXT_OUT_PRE, TEXT_OUT_DUR = 0.20, 0.18
END_ANIM, END_RISE = 0.45, 28
FADE_OUT = 0.4

NAVY_TOP, NAVY_BOTTOM = (13, 24, 50), (7, 10, 20)


def _geometry(key):
    """Где что стоит. Для сцены: окно фото, плашка, зона текста и кегли."""
    if key == "h":
        return dict(
            win=(0, 0, 1010, 1080), badge_size=24,
            badge=lambda w: (1100, 84),
            text_x=1100, text_w=730, align="left", block_cy=592, zone_h=700,
            title_sizes=(104, 96, 88, 80, 72, 64, 56, 48), title_lines=3,
            hook_sizes=(150, 136, 124, 112, 100, 92, 84),
            lh=1.10, kicker=88, gap1=30, gap2=24, sub=38, sub_lines=2,
        )
    return dict(
        win=(0, 0, 1080, 840), badge_size=26,
        badge=lambda w: ((1080 - w) / 2, 884),
        text_x=0, text_w=940, align="center", block_top=962, block_bottom=1436,
        title_sizes=(120, 112, 104, 96, 88, 80, 72, 64), title_lines=3,
        hook_sizes=(168, 156, 144, 132, 120, 108, 96),
        lh=1.08, kicker=0, gap1=0, gap2=22, sub=46, sub_lines=2,
    )


def _gradient(w, h, glow=None, seed=5):
    """Вертикальный градиент (+ мягкое золотое свечение); зерно в 2 уровня — от полос в 8 битах."""
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    arr = np.array(NAVY_TOP, np.float32) * (1 - y) + np.array(NAVY_BOTTOM, np.float32) * y
    arr = np.repeat(arr, w, axis=1)
    if glow:
        cx, cy, radius, strength = glow
        d = np.sqrt(((np.arange(w, dtype=np.float32) - cx) / radius)[None, :] ** 2
                    + ((np.arange(h, dtype=np.float32) - cy) / radius)[:, None] ** 2)
        arr += np.array(GOLD, np.float32) * (np.clip(1 - d, 0, 1) ** 2 * strength)[..., None]
    arr += np.random.default_rng(seed).integers(-2, 3, (h, w, 1), dtype=np.int16)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _endcard_bg(key, path, W, H, glow):
    """Фон концовки: фото под тёмной вуалью — фактура цеха читается, текст поверх остаётся контрастным.
    Нижняя треть дополнительно притемнена: там мелкий текст, а у фото в этом месте блики пола."""
    img = load_photo(path, W / H, W).filter(ImageFilter.GaussianBlur(W // 300))
    bg = np.asarray(Image.blend(img, _gradient(W, H, glow), 0.68), np.float32)
    y = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    bg *= 1 - 0.5 * np.clip((y - 0.55) / 0.45, 0, 1) ** 1.6
    return Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))


def _badge(text, size):
    label = text_layer([text], "bold", size, GOLD, tracking=4)
    img = Image.new("RGBA", (20 + label.width, label.height), (0, 0, 0, 0))
    img.paste(Image.new("RGBA", (6, label.height), (*GOLD, 255)), (0, 0))
    img.paste(label, (20, 0))
    return img


def _fit(text, kind, sizes, max_w, max_lines, max_h, lh, tracking=0):
    """Самый крупный кегль, при котором текст укладывается в ширину, число строк и высоту."""
    for size in sizes:
        fnt = font(kind, size)
        lines = wrap(text, fnt, max_w, tracking)
        if (len(lines) <= max_lines and max(text_width(fnt, ln, tracking) for ln in lines) <= max_w
                and len(lines) * round(size * lh) <= max_h):
            break
    else:
        raise ValueError(f"Текст не помещается даже самым мелким кеглем: «{text}». Сократите его.")
    return size, lines


def _scene_layers(g, scene, first, W):
    """Блок сцены: акцентная черта, заголовок, подзаголовок — крупно, но строго внутри своей зоны."""
    tw = g["text_w"]
    zone = g["zone_h"] if "zone_h" in g else g["block_bottom"] - g["block_top"]
    sub_size, sub_lines = _fit(scene["subtitle"], "regular", (g["sub"], g["sub"] - 4, g["sub"] - 8),
                               tw, g["sub_lines"], 10 ** 6, 1.3)
    sub_h = len(sub_lines) * round(sub_size * 1.3)
    fixed = sub_h + g["gap2"] + (8 + g["gap1"] if g["kicker"] else 0)
    size, lines = _fit(scene["title"], "display", g["hook_sizes"] if first else g["title_sizes"],
                       tw, g["title_lines"], zone - fixed, g["lh"], 2)
    total = fixed + len(lines) * round(size * g["lh"])
    if "block_cy" in g:      # широкая панель: блок по центру; узкая — сверху, заголовок всегда на одном месте
        y = g["block_cy"] - total / 2
    else:
        y = g["block_top"]
    items = []
    if g["kicker"]:
        items.append((Image.new("RGBA", (g["kicker"], 8), (*GOLD, 255)), g["gap1"]))
    items += [
        (text_layer(lines, "display", size, GOLD if first else WHITE, round(size * g["lh"]), 2, g["align"]), g["gap2"]),
        (text_layer(sub_lines, "regular", sub_size, INK if first else MUTED, round(sub_size * 1.3), 0, g["align"]), 0),
    ]
    out = []
    for img, gap in items:
        out.append(Layer(img, g["text_x"] if g["align"] == "left" else (W - img.width) / 2, y))
        y += img.height + gap
    return out


def _endcard(g, brand, W):
    """Элементы концовки с задержкой появления каждого: [(слой, момент)]."""
    left = g["align"] == "left"
    items = []

    def add(lines, kind, size, y, x, color=WHITE, t=0.0, line_h=None, tracking=0):
        img = text_layer(lines, kind, size, color, line_h, tracking, g["align"])
        items.append((Layer(img, x if left else (W - img.width) / 2, y), t))

    if left:
        add([brand["dealer_label"]], "bold", 26, 150, 150, GOLD, 0.00, tracking=4)
        add([brand["name"]], "display", 200, 188, 142, GOLD, 0.05)
        add([brand["tagline"]], "bold", 30, 456, 152, INK, 0.25, tracking=4)
        items.append((Layer(Image.new("RGBA", (160, 6), (*GOLD, 255)), 150, 520), 0.35))
        add([brand["cta"]], "bold", 46, 564, 150, WHITE, 0.45)
        add(brand["address_lines"], "regular", 38, 642, 150, INK, 0.55)
        add([brand["hours"]], "regular", 30, 706, 150, MUTED, 0.65)
        add([brand["hours_note"]], "bold", 30, 754, 150, GOLD, 0.75)
        add([brand["brands_line"]], "regular", 26, 860, 152, MUTED, 1.00, tracking=2)
        add([brand["call_label"]], "bold", 26, 572, 1170, GOLD, 0.60, tracking=4)
        add(brand["phones"], "bold", 62, 616, 1170, WHITE, 0.70, line_h=84)
        add([brand["slogan"]], "regular", 26, 806, 1170, INK, 1.10)
        items.append((Layer(Image.new("RGBA", (8, 660), (*GOLD, 255)), 90, 150), 0.00))
    else:
        add([brand["dealer_label"]], "bold", 28, 365, 0, GOLD, 0.00, tracking=4)
        add([brand["name"]], "display", 190, 413, 0, GOLD, 0.05)
        add([brand["tagline"]], "bold", 28, 625, 0, INK, 0.25, tracking=4)
        items.append((Layer(Image.new("RGBA", (160, 6), (*GOLD, 255)), (W - 160) / 2, 691), 0.35))
        add([brand["cta"]], "bold", 54, 733, 0, WHITE, 0.45)
        add(brand["address_lines"], "regular", 40, 815, 0, INK, 0.55)
        add([brand["hours"]], "regular", 32, 885, 0, MUTED, 0.65)
        add([brand["hours_note"]], "bold", 34, 935, 0, GOLD, 0.75)
        add([brand["call_label"]], "bold", 28, 1015, 0, GOLD, 0.85, tracking=4)
        add(brand["phones"], "bold", 64, 1063, 0, WHITE, 0.95, line_h=88)
        add([brand["slogan"]], "regular", 32, 1237, 0, INK, 1.15)
        add([brand["brands_line"]], "regular", 26, 1305, 0, MUTED, 1.30, tracking=2)
    return items


class _SceneArt:
    """Всё заранее подготовленное для одной сцены: фото в рабочем разрешении и слои текста."""

    def __init__(self, g, scene, index, W):
        wx, wy, ww, wh = g["win"]
        self.win = (wx, wy)
        self.size = (ww, wh)
        self.work = load_photo(os.path.join(ASSETS, "photos", scene["photo"]), ww / wh,
                               round(ww * ZOOM), scene.get("center"))
        self.focus = scene.get("focus", (0.5, 0.5))
        self.push_in = index % 2 == 0
        self.text = _scene_layers(g, scene, index == 0, W)

    def photo(self, u):
        """Кадр окна на момент u (0..1) — камера наезжает на точку focus (или отъезжает)."""
        z = 1 + (ZOOM - 1) * (u if self.push_in else 1 - u)
        wk, hk = self.work.size
        cw, ch = wk / z, hk / z
        fx, fy = self.focus
        cx = (fx + (0.5 - fx) / z) * wk
        cy = (fy + (0.5 - fy) / z) * hk
        return self.work.resize(self.size, Image.Resampling.LANCZOS,
                                box=(cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2))


class Layout:
    """Готовит всё статичное один раз и собирает кадр на любой момент времени."""

    def __init__(self, key, cfg, tl):
        self.key, self.tl = key, tl
        self.W, self.H = (1920, 1080) if key == "h" else (1080, 1920)
        g = self.g = _geometry(key)
        wx, wy, ww, wh = g["win"]
        self.bg = _gradient(self.W, self.H)
        draw = ImageDraw.Draw(self.bg)
        draw.rectangle([wx, wy + wh, wx + ww, wy + wh + 3] if key == "v" else [wx + ww, wy, wx + ww + 3, wy + wh], fill=GOLD)
        badge = _badge(cfg["brand"]["badge"], g["badge_size"])
        self.badge = Layer(badge, *g["badge"](badge.width))
        if key == "v":  # водяной знак в зоне, которую перекрывает интерфейс приложений
            mark = text_layer([cfg["brand"]["name"]], "display", 300, (*GOLD, 18))
            self.bg.paste(mark, ((self.W - mark.width) // 2, 1600), mark)
        self.scenes = [_SceneArt(g, a["scene"], i, self.W) for i, a in enumerate(tl.scenes)]
        self.end_items = _endcard(g, cfg["brand"], self.W)
        glow = (1330, 300, 950, 0.10) if key == "h" else (540, 700, 1100, 0.08)
        photo = cfg["brand"].get("endcard_photo")
        self.end_bg = (_endcard_bg(key, os.path.join(ASSETS, "photos", photo), self.W, self.H, glow)
                       if photo else _gradient(self.W, self.H, glow))
        self.end_hold = self._end_frame(99)

    # ------------------------------------------------------------- части кадра

    def _photo(self, t, i):
        """Окно фотографии: у склейки два соседних кадра растворяются друг в друге за XF."""
        starts = self.tl.starts

        def frame_at(j):
            st = self.tl.scenes[j]
            return self.scenes[j].photo(clamp01((t - st["start"]) / st["dur"]))

        if i > 0 and t < starts[i] + XF / 2:                      # хвост растворения с предыдущей
            return Image.blend(frame_at(i - 1), frame_at(i), (t - starts[i] + XF / 2) / XF)
        if i + 1 < len(starts) and t > starts[i + 1] - XF / 2:    # начало растворения со следующей
            return Image.blend(frame_at(i), frame_at(i + 1), (t - starts[i + 1] + XF / 2) / XF)
        return frame_at(i)

    def _scene(self, t):
        i = self.tl.index_at(t)
        st, art = self.tl.scenes[i], self.scenes[i]
        canvas = self.bg.copy()
        canvas.paste(self._photo(t, i), art.win)
        end = self.tl.endcard_start
        blit(canvas, self.badge, ease_out((t - 0.30) / 0.5) * (1 - ease_out((t - end + 0.45) / 0.30)))
        local = t - st["start"]
        e = ease_out((local - (0.04 if i == 0 else TEXT_IN)) / (0.30 if i == 0 else TEXT_IN_DUR))
        out = ease_out((local - st["dur"] + TEXT_OUT_PRE) / TEXT_OUT_DUR)
        if e > 0 and out < 1:
            for layer in art.text:
                blit(canvas, layer, e * (1 - out), (1 - e) * TEXT_RISE)
        return canvas

    def _end_frame(self, t):
        canvas = self.end_bg.copy()
        for layer, t0 in self.end_items:
            e = ease_out((t - t0) / END_ANIM)
            blit(canvas, layer, e, (1 - e) * END_RISE)
        return canvas

    # ------------------------------------------------------------- кадр целиком

    def frame(self, t):
        """Кадр (PIL RGB) на момент t."""
        te = t - self.tl.endcard_start
        if te >= END_XF / 2:
            img = self.end_hold.copy() if te > 2.0 else self._end_frame(te)
        elif te > -END_XF / 2:
            img = Image.blend(self._scene(t), self._end_frame(max(te, 0.0)), (te + END_XF / 2) / END_XF)
        else:
            img = self._scene(t)
        left = self.tl.total - t
        if left < FADE_OUT:
            img = Image.blend(Image.new("RGB", img.size, (0, 0, 0)), img, max(left / FADE_OUT, 0.0))
        return img

    def stills(self):
        """Кадры для проверки: каждая сцена в середине, концовка в сборе → [(имя, кадр)]."""
        shots = [(s["scene"]["id"], s["start"] + min(s["dur"] * 0.6, s["dur"] - 0.6)) for s in self.tl.scenes]
        shots.append(("endcard", self.tl.endcard_start + 2.5))
        return [(f"{self.key}_{name}.jpg", self.frame(t)) for name, t in shots]
