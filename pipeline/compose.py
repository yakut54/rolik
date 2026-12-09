"""Композиция кадра для двух форматов: 16:9 и 9:16.

Язык один: один сильный визуал на весь кадр, текст поверх мягкого скрима.
Фото или видео заполняет кадр целиком; затемнение слева (16:9) или снизу (9:16)
держит читаемость заголовка. Документ (сертификат) подаётся карточкой на
размытой подложке — текст поверх документа не кладётся, иначе получается
«текст на тексте».

Для вертикали учтены «опасные зоны» интерфейсов Reels / Shorts / VK Клипов
(верх ~250 px и низ ~480 px перекрываются кнопками) — весь текст внутри.
"""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import video
from .common import (ACCENT, ASSETS, GOLD, INK, MUTED, ROOT, WHITE, Layer, blit,
                     clamp01, ease_out, font, load_photo, text_layer, text_width, wrap)

ZOOM = 1.08            # наезд камеры за сцену
XF = 0.45              # перекрёстное растворение фотографий, с
END_XF = 0.5           # растворение в концовку, с
TEXT_IN, TEXT_IN_DUR, TEXT_RISE = 0.10, 0.40, 40
TEXT_STAGGER = 0.10    # каскад блока: каждый элемент стартует чуть позже предыдущего, с
TEXT_DRIFT = 26        # выезд заголовка к месту, px
DRIFT = 0.012          # лёгкий панорамный сдвиг камеры за сцену
TEXT_OUT_PRE, TEXT_OUT_DUR = 0.20, 0.18
END_ANIM, END_RISE = 0.45, 28
FADE_OUT = 0.4

NAVY_TOP, NAVY_BOTTOM = (13, 24, 50), (7, 10, 20)
SCRIM = (6, 10, 22)


def _geometry(key):
    """Где что стоит. Кадр теперь один: фото/видео на всю площадь, текст поверх."""
    if key == "h":
        return dict(
            win=(0, 0, 1920, 1080), badge_size=24,
            badge=lambda w: (130, 84),
            text_x=130, text_w=1120, align="left", block_cy=560, zone_h=780,
            title_sizes=(116, 108, 100, 92, 84, 76, 68, 60), title_lines=3,
            hook_sizes=(168, 156, 144, 132, 120, 108, 96),
            lh=1.10, kicker=88, gap1=30, gap2=24, sub=40, sub_lines=2,
            card_h=800, card_margin=130,
        )
    return dict(
        win=(0, 0, 1080, 1920), badge_size=26,
        badge=lambda w: ((1080 - w) / 2, 250),
        text_x=0, text_w=920, align="center", anchor_bottom=1400, zone_h=820,
        title_sizes=(116, 108, 100, 92, 84, 76, 68, 60), title_lines=3,
        hook_sizes=(168, 156, 144, 132, 120, 108, 96),
        lh=1.08, kicker=88, gap1=22, gap2=22, sub=46, sub_lines=2,
        card_h=660, card_top=344,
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
        arr += np.array(ACCENT, np.float32) * (np.clip(1 - d, 0, 1) ** 2 * strength)[..., None]
    arr += np.random.default_rng(seed).integers(-2, 3, (h, w, 1), dtype=np.int16)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _vignette(W, H, strength=0.13):
    """Лёгкое виньетирование: кинематографичный фокус к центру кадра."""
    xx = np.linspace(-1, 1, W, dtype=np.float32)[None, :]
    yy = np.linspace(-1, 1, H, dtype=np.float32)[:, None]
    d = np.sqrt(xx ** 2 + (yy * 0.92) ** 2)
    a = np.round(np.clip((d - 0.62) / 0.75, 0, 1) ** 1.7 * strength * 255).astype(np.uint8)
    return Image.new("RGB", (W, H), 0), Image.fromarray(a, "L")


def _scrim(W, H, key):
    """Затемнение под текстом: слева в 16:9, снизу в 9:16 (+ верх под плашку).
    Наклон мягкий и длинный: на плоских поверхностях (небо, стены) короткий
    градиент даёт видимую горизонтальную ступеньку поперёк кадра."""
    if key == "h":
        x = np.arange(W, dtype=np.float32)[None, :] / W
        a = np.clip((0.86 - x) / 0.24, 0, 1) ** 1.2 * 0.80
        a = np.broadcast_to(a, (H, W))
    else:
        y = np.arange(H, dtype=np.float32)[:, None] / H
        low = np.clip((y - 0.32) / 0.22, 0, 1) ** 1.35 * 0.86
        top = np.clip((0.18 - y) / 0.16, 0, 1) * 0.40
        a = np.broadcast_to(np.maximum(low, top), (H, W))
    overlay = Image.new("RGB", (W, H), SCRIM)
    return overlay, Image.fromarray(np.round(a * 255).astype(np.uint8), "L")


def _cool(img):
    """Фото сцен: тени чуть в холод — современный «технический» тон.
    Концовку не касается — там фото идёт напрямую через load_photo."""
    a = np.asarray(img, dtype=np.float32).copy()
    lum = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    m = np.clip((0.45 * 255 - lum) / (0.45 * 255), 0, 1) ** 1.3
    a[..., 0] -= 10 * m
    a[..., 2] += 12 * m
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _badge(text, size):
    label = text_layer([text], "bold", size, ACCENT, tracking=4)
    img = Image.new("RGBA", (20 + label.width, label.height), (0, 0, 0, 0))
    img.paste(Image.new("RGBA", (6, label.height), (*ACCENT, 255)), (0, 0))
    img.paste(label, (20, 0))
    return img


def _badge_plate(badge, pad=(16, 11)):
    """Плашка под бейдж: читается на любом, даже светлом фото."""
    plate = Image.new("RGBA", (badge.width + 2 * pad[0], badge.height + 2 * pad[1]),
                      (0, 0, 0, 0))
    d = ImageDraw.Draw(plate)
    d.rounded_rectangle([0, 0, plate.width - 1, plate.height - 1], radius=6,
                        fill=(*SCRIM, 150))
    plate.paste(badge, pad, badge)
    return plate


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
    """Блок сцены: акцентная черта, заголовок, подзаголовок — поверх скрима.
    Возвращает (слои, типы) — тип задаёт анимацию: черта вырастает вширь, текст приходит каскадом.
    lh у сцены можно переопределить в content.json (поле «lh») — иначе берётся из геометрии формата."""
    lh = scene.get("lh", g["lh"])
    tw = g["text_w"]
    zone = g["zone_h"]
    sub_size, sub_lines = _fit(scene["subtitle"], "regular", (g["sub"], g["sub"] - 4, g["sub"] - 8),
                               tw, g["sub_lines"], 10 ** 6, 1.3)
    sub_h = len(sub_lines) * round(sub_size * 1.3)
    fixed = sub_h + g["gap2"] + (8 + g["gap1"] if g["kicker"] and not first else 0)
    size, lines = _fit(scene["title"], "display", g["hook_sizes"] if first else g["title_sizes"],
                       tw, g["title_lines"], zone - fixed, lh, 2)
    bar = g["kicker"] and not first
    bar_gap = max(g["gap1"], round(size * 0.33)) if bar else 0
    fixed = sub_h + g["gap2"] + (8 + bar_gap if bar else 0)
    total = fixed + len(lines) * round(size * lh)
    if "block_cy" in g:                 # широкая панель: блок по центру
        y = g["block_cy"] - total / 2
    elif "anchor_bottom" in g:          # вертикаль: блок прижат к нижней границе безопасной зоны
        y = g["anchor_bottom"] - total
    else:
        y = g["block_top"]
    items = []
    if g["kicker"] and not first:
        # У хука заголовок уже набран акцентным цветом: черта над ним — второй акцент,
        # она читается как случайный штрих. Просвет под чертой к тому же растёт вместе
        # с кеглем: при фиксированных 30 px над крупным заголовком черта превращается
        # в надстрочный знак над первой буквой.
        items.append((Image.new("RGBA", (g["kicker"], 8), (*ACCENT, 255)),
                      max(g["gap1"], round(size * 0.42)), "bar"))
    items += [
        (text_layer(lines, "display", size, ACCENT if first else WHITE, round(size * lh), 2, g["align"]),
         g["gap2"], "text"),
        (text_layer(sub_lines, "regular", sub_size, INK if first else MUTED, round(sub_size * 1.3), 0, g["align"]),
         0, "text"),
    ]
    out = []
    for img, gap, _kind in items:
        out.append(Layer(img, g["text_x"] if g["align"] == "left" else (W - img.width) / 2, y))
        y += img.height + gap
    return out, [kind for _img, _gap, kind in items]


def _endcard(g, brand, W):
    """Элементы концовки с задержкой появления каждого: [(слой, момент)]."""
    left = g["align"] == "left"
    items = []

    def add(lines, kind, size, y, x, color=WHITE, t=0.0, line_h=None, tracking=0):
        img = text_layer(lines, kind, size, color, line_h, tracking, g["align"])
        items.append((Layer(img, x if left else (W - img.width) / 2, y), t))

    if left:
        add([brand["dealer_label"]], "bold", 26, 150, 150, ACCENT, 0.00, tracking=4)
        add([brand["name"]], "display", 200, 188, 142, ACCENT, 0.05)
        add([brand["tagline"]], "bold", 30, 456, 152, INK, 0.25, tracking=4)
        items.append((Layer(Image.new("RGBA", (160, 6), (*ACCENT, 255)), 150, 520), 0.35))
        add([brand["cta"]], "bold", 46, 564, 150, WHITE, 0.45)
        add(brand["address_lines"], "regular", 38, 642, 150, INK, 0.55)
        add([brand["hours"]], "regular", 30, 706, 150, MUTED, 0.65)
        add([brand["hours_note"]], "bold", 30, 754, 150, ACCENT, 0.75)
        add([brand["brands_line"]], "regular", 26, 860, 152, MUTED, 1.00, tracking=2)
        add([brand["call_label"]], "bold", 26, 572, 1170, ACCENT, 0.60, tracking=4)
        add(brand["phones"], "bold", 62, 616, 1170, WHITE, 0.70, line_h=84)
        add([brand["slogan"]], "regular", 26, 806, 1170, INK, 1.10)
        items.append((Layer(Image.new("RGBA", (8, 660), (*ACCENT, 255)), 90, 150), 0.00))
    else:
        add([brand["dealer_label"]], "bold", 28, 365, 0, ACCENT, 0.00, tracking=4)
        add([brand["name"]], "display", 190, 413, 0, ACCENT, 0.05)
        add([brand["tagline"]], "bold", 28, 625, 0, INK, 0.25, tracking=4)
        items.append((Layer(Image.new("RGBA", (160, 6), (*ACCENT, 255)), (W - 160) / 2, 691), 0.35))
        add([brand["cta"]], "bold", 54, 733, 0, WHITE, 0.45)
        add(brand["address_lines"], "regular", 40, 815, 0, INK, 0.55)
        add([brand["hours"]], "regular", 32, 885, 0, MUTED, 0.65)
        add([brand["hours_note"]], "bold", 34, 935, 0, ACCENT, 0.75)
        add([brand["call_label"]], "bold", 28, 1015, 0, ACCENT, 0.85, tracking=4)
        add(brand["phones"], "bold", 64, 1063, 0, WHITE, 0.95, line_h=88)
        add([brand["slogan"]], "regular", 32, 1237, 0, INK, 1.15)
        add([brand["brands_line"]], "regular", 26, 1305, 0, MUTED, 1.30, tracking=2)
    return items


def _endcard_bg(key, path, W, H, glow):
    """Фон концовки: фото под тёмной вуалью — фактура цеха читается, текст поверх остаётся контрастным.
    Нижняя треть дополнительно притемнена: там мелкий текст, а у фото в этом месте блики пола."""
    img = load_photo(path, W / H, W).filter(ImageFilter.GaussianBlur(W // 300))
    bg = np.asarray(Image.blend(img, _gradient(W, H, glow), 0.68), np.float32)
    y = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    bg *= 1 - 0.5 * np.clip((y - 0.55) / 0.45, 0, 1) ** 1.6
    return Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))


def _card_backdrop(path, W, H, center, glow):
    """Подложка под карточку документа: сильно размытое фото, смешанное с фирменным
    нейви. Вуаль слабее, чем у сцен: иначе фон уходит в ровный чёрный и документ
    «висит в пустоте» — белая карточка на чёрном не читается как предмет."""
    img = load_photo(path, W / H, W, center).filter(
        ImageFilter.GaussianBlur(max(W, H) // 40))
    a = np.asarray(img, np.float32)
    g = np.asarray(_gradient(W, H, glow), np.float32)
    a = a * 0.45 + g * 0.55
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _card_art(path, height):
    """Сам документ: чёткая карточка с тенью, вписанная по высоте без обрезки."""
    src = Image.open(path).convert("RGB")
    w = round(src.width * height / src.height)
    card = src.resize((w, height), Image.Resampling.LANCZOS)
    card = card.filter(ImageFilter.UnsharpMask(radius=1.0, percent=45, threshold=2))
    pad, blur = 64, 28
    plate = Image.new("RGBA", (w + 2 * pad, height + 2 * pad), (0, 0, 0, 0))
    shadow = Image.new("RGBA", plate.size, (0, 0, 0, 0))
    shadow.paste(Image.new("RGBA", (w, height), (0, 0, 0, 155)), (pad, pad))
    plate = Image.alpha_composite(plate, shadow.filter(ImageFilter.GaussianBlur(blur)))
    plate.paste(card, (pad, pad))
    return plate, w, pad


def _lift(img, k=1.0):
    """Осветление середины с сохранением чёрного и белого: k>1 — ярче.
    Одна и та же LUT на каждый кадр сцены, поэтому у видео нет мерцания."""
    if not k or k == 1.0:
        return img
    return img.point([round(255.0 * (i / 255.0) ** (1.0 / k)) for i in range(256)] * 3)


class _SceneArt:
    """Всё заранее подготовленное для одной сцены: фото или клип на весь кадр,
    при необходимости — карточка документа, и слои текста."""

    def __init__(self, g, scene, index, W, H, key):
        wx, wy, ww, wh = g["win"]
        self.win = (wx, wy)
        self.size = (ww, wh)
        self.focus = scene.get("focus", (0.5, 0.5))
        self.push_in = index % 2 == 0
        self.lift = scene.get("lift", 1.0)
        self.card = bool(scene.get("card"))
        path = os.path.join(ASSETS, "photos", scene.get("photo", ""))
        if "video" in scene:
            self.video = video.load(os.path.join(ROOT, scene["video"]))
            self.work = None
            self.center = scene.get("center", (0.5, 0.5))
            self.card_layer = None
        else:
            self.video = None
            self.center = scene.get("center", (0.5, 0.5))
            if self.card:
                self.work = _card_backdrop(path, ww, wh, self.center,
                                       ((1330, 300, 950, 0.10) if key == "h"
                                        else (540, 700, 1100, 0.08)))
                plate, cw, pad = _card_art(path, g["card_h"])
                if key == "h":
                    cx = W - g["card_margin"] - cw
                    cy = (H - g["card_h"]) / 2
                else:
                    cx = (W - cw) / 2
                    cy = g["card_top"]
                self.card_layer = Layer(plate, cx - pad, cy - pad)
            else:
                self.card_layer = None
                self.work = _cool(_lift(load_photo(path, ww / wh, round(ww * ZOOM),
                                                   self.center), self.lift))
        self.text, self.kinds = _scene_layers(g, scene, index == 0, W)
        if self.card:
            # Документ сам работает акцентом кадра: черта над заголовком лишняя,
            # а в вертикали ещё и упирается в нижний край карточки.
            keep = [n for n, k in enumerate(self.kinds) if k != "bar"]
            self.text = [self.text[n] for n in keep]
            self.kinds = [self.kinds[n] for n in keep]

    def photo(self, u):
        """Кадр на момент u (0..1). Фото: наезд на точку focus (или отъезд) и лёгкий
        панорамный дрейф. Видео: клип растянут на всю сцену, без наезда.
        Карточка документа: статичная подложка, камера не ходит."""
        if self.card:
            return self.work
        if self.video is not None:
            fps, w, h, frames = self.video
            img = video.frame(self.video, clamp01(u) * (len(frames) - 1) / fps)
            ww, wh = self.size
            cw = min(w, h * ww / wh)
            ch = cw * wh / ww
            cx, cy = self.center
            x0 = min(max(cx * w - cw / 2, 0.0), w - cw)
            y0 = min(max(cy * h - ch / 2, 0.0), h - ch)
            img = img.resize((ww, wh), Image.Resampling.LANCZOS, box=(x0, y0, x0 + cw, y0 + ch))
            img = img.filter(ImageFilter.UnsharpMask(radius=1.4, percent=55, threshold=3))
            return _cool(_lift(img, self.lift))
        z = 1 + (ZOOM - 1) * (u if self.push_in else 1 - u)
        wk, hk = self.work.size
        cw, ch = wk / z, hk / z
        fx, fy = self.focus
        fx += DRIFT * (u - 0.5) * (1 if self.push_in else -1)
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
        self.bg = _gradient(self.W, self.H)
        self._scrim = _scrim(self.W, self.H, key)
        self._vig = _vignette(self.W, self.H)
        badge = _badge_plate(_badge(cfg["brand"]["badge"], g["badge_size"]))
        self.badge = Layer(badge, *g["badge"](badge.width))
        self.scenes = [_SceneArt(g, a["scene"], i, self.W, self.H, key)
                       for i, a in enumerate(tl.scenes)]
        self.end_items = _endcard(g, cfg["brand"], self.W)
        glow = (1330, 300, 950, 0.10) if key == "h" else (540, 700, 1100, 0.08)
        photo = cfg["brand"].get("endcard_photo")
        self.end_bg = (_endcard_bg(key, os.path.join(ASSETS, "photos", photo), self.W, self.H, glow)
                       if photo else _gradient(self.W, self.H, glow))
        self.end_hold = self._end_frame(99)

    # ------------------------------------------------------------- части кадра

    def _photo(self, t, i):
        """Кадр сцены: у склейки два соседних кадра растворяются друг в друге за XF."""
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
        canvas.paste(self._scrim[0], (0, 0), self._scrim[1])
        local = t - st["start"]
        if art.card_layer is not None:       # документ: карточка проявляется и чуть поднимается
            e = ease_out((local - 0.05) / 0.5)
            blit(canvas, art.card_layer, e, (1 - e) * END_RISE)
        end = self.tl.endcard_start
        blit(canvas, self.badge, ease_out((t - 0.30) / 0.5) * (1 - ease_out((t - end + 0.45) / 0.30)))
        base, dur = (0.04, 0.30) if i == 0 else (TEXT_IN, TEXT_IN_DUR)
        out = ease_out((local - st["dur"] + TEXT_OUT_PRE) / TEXT_OUT_DUR)
        if out < 1:
            for n, (kind, layer) in enumerate(zip(art.kinds, art.text)):
                e = ease_out((local - base - TEXT_STAGGER * n) / dur)
                if e <= 0:
                    continue
                if kind == "bar":            # акцентная черта вырастает в ширину
                    w = max(int(round(layer.width * e)), 1)
                    x = layer.x if self.g["align"] == "left" else layer.x + (layer.width - w) / 2
                    bar = Layer(Image.new("RGBA", (w, layer.height), (*ACCENT, 255)), x, layer.y)
                    blit(canvas, bar, min(e * (1 - out) * 1.6, 1.0))
                else:                        # текст: подъём и выезд к месту, элементы — каскадом
                    dx = (1 - e) * -TEXT_DRIFT if self.g["align"] == "left" else 0.0
                    blit(canvas, layer, e * (1 - out), (1 - e) * TEXT_RISE, dx)
        canvas.paste(self._vig[0], (0, 0), self._vig[1])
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
