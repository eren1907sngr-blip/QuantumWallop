"""Draw the pixel art of the app in ``assets/app``.

``hello.png`` is a strip of 16 frames (the mascot waving), ``csv.png`` the picture in the upload boxes,
``terminal.png`` the window on the API and MCP pages, ``connect.png`` the MCP page's strip of 16 frames (the mascot
joining two computers) and ``tools.png`` its three icons. The app shows them at whole multiples of their size::

    python scripts/draw_app_art.py
"""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

INK, TEAL, LIGHT, SHADE, DEEP, WHITE = "#043c40", "#0fe6cc", "#a6fff0", "#0fb9ab", "#0b8f8c", "#ffffff"
OUT = Path(__file__).resolve().parents[1] / "assets" / "app"
W, H, FRAMES = 88, 72, 16
CX, CY, R = 38, 38, 16


def outlined(im: Image.Image, width: int = 1) -> Image.Image:
    """The drawing with a dark line around it."""
    grown = alpha = im.getchannel("A")
    for dx in range(-width, width + 1):
        for dy in range(-width, width + 1):
            if abs(dx) + abs(dy) <= width:
                moved = Image.new("L", im.size)
                moved.paste(alpha, (dx, dy))
                grown = ImageChops.lighter(grown, moved)
    out = Image.new("RGBA", im.size)
    out.paste(INK, (0, 0), grown)
    out.alpha_composite(im)
    return out


def ellipse(tilt: int, a: float, b: float, size: tuple[int, int] = (W, H), at: tuple[int, int] = (CX, CY)) -> Image.Image:
    """A filled, tilted ellipse around the body as a mask."""
    (w, h), (cx, cy) = size, at
    mask = Image.new("L", size)
    c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
    for y in range(h):
        for x in range(w):
            u, v = (x - cx) * c + (y - cy) * s, (y - cy) * c - (x - cx) * s
            if (u / a) ** 2 + (v / b) ** 2 <= 1:
                mask.putpixel((x, y), 255)
    if tilt == 90:  # only its upper half shows: the legs stand where the lower one would be
        mask.paste(0, (0, cy, w, h))
    return mask


ORBITS = ((90, 33, 11), (28, 35, 11), (-28, 35, 11))


def rings(im: Image.Image, f: int, orbits: tuple = ORBITS, at: tuple[int, int] = (CX, CY)) -> None:
    """Three orbits: white inside, a teal rim, a dark line, and one electron on each."""
    cx, cy = at
    masks = [tuple(ellipse(t, a - cut, b - cut, im.size, at) for cut in (0, 1.6, 2.8)) for t, a, b in orbits]
    for outer, _, _ in masks:
        im.paste(WHITE, (0, 0), outer)
    for _, inner, core in masks:
        im.paste("#7df3e3", (0, 0), ImageChops.subtract(inner, core))
    for outer, inner, _ in masks:
        im.paste("#0a5f60", (0, 0), ImageChops.subtract(outer, inner))
    d = ImageDraw.Draw(im)
    for k, (tilt, a, b) in enumerate(orbits):
        t, r = 2 * math.pi * (f / FRAMES + k / 3), math.radians(tilt)
        u, v = (a - 2) * math.cos(t), (b - 2) * math.sin(t)
        x, y = round(cx + u * math.cos(r) - v * math.sin(r)), round(cy + u * math.sin(r) + v * math.cos(r))
        if tilt == 90 and y > cy:
            continue
        d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=TEAL, outline=INK)
        d.rectangle((x - 1, y - 1, x, y), fill=WHITE)


def hello(f: int) -> Image.Image:
    """One frame: orbits behind, then legs, body, face and the waving arm."""
    im = Image.new("RGBA", (W, H))
    d = ImageDraw.Draw(im)
    rings(im, f)
    d.rectangle((CX - 24, 68, CX + 26, 69), fill="#9bdcd6")
    d.rectangle((CX - 18, 70, CX + 20, 70), fill="#9bdcd6")
    # legs and shoes
    for x, toe in ((CX - 8, -5), (CX + 6, 5)):
        d.rectangle((x, CY + R - 2, x + 2, 64), fill=INK)
        d.line((x + 1, CY + R + 1, x + 1, 63), fill=DEEP)
        shoe = Image.new("RGBA", im.size)
        s = ImageDraw.Draw(shoe)
        left, right = min(x - 1, x + toe), max(x + 3, x + 2 + toe)
        s.rectangle((left + 1, 64, right - 1, 64), fill=LIGHT)
        s.rectangle((left, 65, right, 67), fill=TEAL)
        im.alpha_composite(outlined(shoe))
    # arm at rest
    d.line((CX - 14, CY + 8, CX - 19, CY + 14), fill=INK, width=3)
    hand = Image.new("RGBA", im.size)
    h = ImageDraw.Draw(hand)
    h.rectangle((CX - 22, CY + 15, CX - 18, CY + 18), fill=TEAL)
    h.point((CX - 20, CY + 14), fill=TEAL)
    im.alpha_composite(outlined(hand))
    # body
    ball = Image.new("RGBA", im.size)
    for y in range(-R, R + 1):
        for x in range(-R, R + 1):
            if x * x + y * y <= (R + .3) ** 2:
                q = math.hypot(x - 4, y + 4)
                ball.putpixel((CX + x, CY + y), tuple(bytes.fromhex(
                    (TEAL if q < 15 else SHADE if q < 18.6 else DEEP)[1:])) + (255,))
    b = ImageDraw.Draw(ball)
    b.line((CX + 3, CY - 13, CX + 6, CY - 12), fill=LIGHT)
    b.line((CX + 8, CY - 11, CX + 10, CY - 9), fill=LIGHT)
    im.alpha_composite(outlined(ball))
    # face
    for x in (CX - 6, CX + 6):
        if f == 13:  # blink
            d.line((x - 1, CY, x + 3, CY), fill=INK)
        else:
            d.rectangle((x, CY - 4, x + 2, CY + 1), fill=INK)
            d.rectangle((x - 1, CY - 3, x + 3, CY), fill=INK)
            d.rectangle((x + 1, CY - 3, x + 2, CY - 2), fill=WHITE)
    d.rectangle((CX - 2, CY + 3, CX + 4, CY + 5), fill=INK)
    d.rectangle((CX - 1, CY + 6, CX + 3, CY + 7), fill=INK)
    d.line((CX, CY + 6, CX + 2, CY + 6), fill="#ef9f9c")
    # waving arm
    swing = round(2 * math.sin(2 * math.pi * f / 8))
    hx, hy = CX + 32 + swing, CY - 9 - abs(swing) // 2
    d.line((CX + 15, CY + 4, CX + 20, CY + 3, hx - 2, hy + 5), fill=INK, width=3, joint="curve")
    palm = Image.new("RGBA", im.size)
    p = ImageDraw.Draw(palm)
    p.rectangle((hx - 3, hy - 1, hx + 3, hy + 4), fill=TEAL)
    p.rectangle((hx, hy - 3, hx + 2, hy), fill=TEAL)
    p.rectangle((hx - 4, hy - 2, hx - 3, hy + 2), fill=TEAL)
    im.alpha_composite(outlined(palm))
    if f % 8 < 5:  # the marks next to the hand
        for line in ((CX + 30, 11, CX + 30, 17), (CX + 41, 12, CX + 37, 18), (CX + 48, 21, CX + 43, 24)):
            d.line(line, fill=INK, width=2)
    return im


LETTERS = {"C": "####/#.../#.../#.../####", "S": "####/#.../####/...#/####", "V": "#..#/#..#/#..#/.##./.##."}


def csv_icon() -> Image.Image:
    """A sheet of paper in a teal CSV sleeve."""
    im = Image.new("RGBA", (50, 28))
    d = ImageDraw.Draw(im)
    d.polygon([(14, 0), (30, 0), (36, 6), (36, 20), (14, 20)], fill=WHITE, outline=INK)
    d.polygon([(30, 0), (30, 6), (36, 6)], fill=TEAL, outline=INK)
    d.line((18, 6, 26, 6), fill=DEEP)
    d.line((18, 10, 32, 10), fill=DEEP)
    d.rectangle((12, 14, 38, 27), fill=TEAL, outline=INK)
    for x, y in ((12, 14), (38, 14), (12, 27), (38, 27)):
        im.putpixel((x, y), (0, 0, 0, 0))
    for k, char in enumerate("CSV"):
        for j, row in enumerate(LETTERS[char].split("/")):
            for i, c in enumerate(row):
                if c == "#":
                    d.point((18 + 5 * k + i, 18 + j), fill=INK)
    for side in (1, -1):
        for line in ((3, 4, 6, 7), (0, 12, 4, 13)):
            d.line([v if n % 2 else (v if side > 0 else 49 - v) for n, v in enumerate(line)], fill=TEAL, width=1)
    return im


def terminal() -> Image.Image:
    """A small window with a prompt."""
    im = Image.new("RGBA", (34, 30))
    d = ImageDraw.Draw(im)
    d.rectangle((2, 0, 31, 29), fill=INK)
    d.rectangle((0, 2, 33, 27), fill=INK)
    d.rectangle((1, 1, 32, 28), fill=INK)
    d.rectangle((2, 2, 31, 27), fill=TEAL)
    for x in (5, 8, 11):
        d.rectangle((x, 4, x + 1, 5), fill=INK)
    d.rectangle((4, 8, 29, 25), fill=INK)
    for x, y in ((8, 11), (10, 13), (12, 15), (10, 17), (8, 19)):
        d.rectangle((x, y, x + 1, y + 1), fill=WHITE)
    d.rectangle((15, 20, 21, 21), fill=WHITE)
    return im


def computer(im: Image.Image, left: int, cursor: bool) -> None:
    """A computer with a prompt on its screen, 48 pixels wide."""
    pc = Image.new("RGBA", im.size)
    d = ImageDraw.Draw(pc)
    d.rectangle((left + 2, 30, left + 45, 61), fill=TEAL)
    d.rectangle((left + 42, 30, left + 45, 61), fill=SHADE)
    d.rectangle((left + 2, 59, left + 45, 61), fill=SHADE)
    d.rectangle((left + 12, 64, left + 35, 69), fill=SHADE)
    d.rectangle((left + 3, 72, left + 44, 77), fill=TEAL)
    d.rectangle((left + 3, 76, left + 44, 77), fill=SHADE)
    d.rectangle((left + 7, 34, left + 38, 55), fill=INK)
    for k, (x, y) in enumerate(((0, 0), (2, 2), (4, 4), (2, 6), (0, 8))):
        d.rectangle((left + 11 + x, 39 + y, left + 12 + x, 40 + y), fill=WHITE if k != 2 else LIGHT)
    if cursor:
        d.rectangle((left + 19, 48, left + 25, 49), fill=WHITE)
    d.line((left + 5, 32, left + 20, 32), fill=LIGHT)
    d.rectangle((left + 34, 74, left + 39, 74), fill=INK)
    ground = ImageDraw.Draw(im)
    ground.rectangle((left - 4, 79, left + 51, 81), fill="#9bdcd6")
    ground.rectangle((left + 1, 82, left + 46, 83), fill="#9bdcd6")
    im.alpha_composite(outlined(pc, 2))


def connect(f: int) -> Image.Image:
    """One frame: the mascot holds a cable to the computer on each side, and a signal runs along them."""
    im = Image.new("RGBA", (220, 88))
    d = ImageDraw.Draw(im)
    cx, cy, r = 110, 47, 15
    computer(im, 6, f % 8 < 5)
    computer(im, 166, (f + 4) % 8 < 5)
    petals = Image.new("RGBA", im.size)
    rings(petals, f, ((90, 31, 11), (32, 30, 11), (-32, 30, 11)), (cx, cy))
    im.alpha_composite(outlined(petals))
    d.rectangle((cx - 24, 81, cx + 24, 83), fill="#9bdcd6")
    for x, toe in ((cx - 8, -4), (cx + 6, 4)):
        d.rectangle((x, cy + r - 2, x + 2, 80), fill=INK)
        d.rectangle((min(x, x + toe), 79, max(x + 2, x + 2 + toe), 81), fill=INK)
    for side in (-1, 1):  # cable, hand and plug
        path = [(cx + side * (r - 1), cy + 3), (cx + side * 30, cy + 6), (cx + side * 41, cy + 4), (cx + side * 58, cy + 7)]
        d.line(path, fill=INK, width=3, joint="curve")
        plug = Image.new("RGBA", im.size)
        p = ImageDraw.Draw(plug)
        x = cx + side * 42
        p.rectangle((x - 3, cy + 1, x + 3, cy + 7), fill=TEAL)
        p.rectangle((x - 2, cy, x + 2, cy + 8), fill=TEAL)
        p.rectangle((x - 1, cy + 2, x, cy + 3), fill=WHITE)
        im.alpha_composite(outlined(plug, 2))
        step = (f % 8) / 7  # from the mascot to the computer
        sx = round(cx + side * (r + 3 + step * (51 - r)))
        if not x - 6 <= sx <= x + 6:
            d.rectangle((sx - 1, cy + 4, sx + 1, cy + 6), fill=LIGHT)
    ball = Image.new("RGBA", im.size)
    for y in range(-r, r + 1):
        for x in range(-r, r + 1):
            if x * x + y * y <= (r + .3) ** 2:
                q = math.hypot(x - 3, y + 3)
                ball.putpixel((cx + x, cy + y), tuple(bytes.fromhex((TEAL if q < 14.5 else SHADE)[1:])) + (255,))
    im.alpha_composite(outlined(ball, 2))
    d.line((cx + 4, cy - 12, cx + 8, cy - 10), fill=LIGHT)
    for x in (cx - 6, cx + 5):
        d.rectangle((x, cy + (-1 if f == 13 else -4), x + 1, cy), fill=INK)
    d.line([(cx - 5, cy + 4), (cx - 3, cy + 6), (cx + 3, cy + 6), (cx + 5, cy + 4)], fill=INK, width=2)
    if f % 8 < 5:
        for line in ((cx, 1, cx, 8), (cx - 19, 7, cx - 14, 12), (cx + 19, 7, cx + 14, 12)):
            d.line(line, fill=INK, width=3)
    return im


def tools() -> Image.Image:
    """Bars, trophy and flask next to each other, 30 x 30 each."""
    im = Image.new("RGBA", (90, 30))
    for k in range(3):
        one = Image.new("RGBA", (30, 30))
        d = ImageDraw.Draw(one)
        if k == 0:
            for x, top in ((3, 18), (12, 11), (21, 4)):
                d.rectangle((x, top, x + 5, 26), fill=TEAL)
                d.line((x + 5, top, x + 5, 26), fill=SHADE)
                d.line((x, top, x, 26), fill=LIGHT)
        elif k == 1:
            for x in (3, 22):  # handles
                d.rectangle((x, 6, x + 4, 12), fill=SHADE)
            d.rectangle((8, 3, 21, 13), fill=TEAL)
            d.rectangle((10, 14, 19, 16), fill=TEAL)
            d.rectangle((13, 17, 16, 22), fill=SHADE)
            d.rectangle((9, 23, 20, 26), fill=TEAL)
            d.line((10, 5, 10, 11), fill=LIGHT)
        else:
            d.rectangle((10, 3, 19, 5), fill=TEAL)
            d.rectangle((12, 6, 17, 11), fill=WHITE)
            for y in range(12, 27):
                half = min(11, 3 + (y - 12) * 2 // 3)
                d.line((15 - half, y, 14 + half, y), fill=WHITE if y < 17 else TEAL)
            d.line((8, 25, 21, 25), fill=SHADE)
            d.rectangle((12, 19, 13, 20), fill=LIGHT)
            d.rectangle((16, 22, 17, 23), fill=LIGHT)
        one = outlined(one, 2)
        if k == 1:  # the holes in the handles
            ImageDraw.Draw(one).rectangle((4, 8, 5, 10), fill=(0, 0, 0, 0))
            ImageDraw.Draw(one).rectangle((24, 8, 25, 10), fill=(0, 0, 0, 0))
        im.paste(one, (30 * k, 0))
    return im


def main() -> None:
    """Write the files."""
    OUT.mkdir(parents=True, exist_ok=True)
    strip = Image.new("RGBA", (W * FRAMES, H))
    for f in range(FRAMES):
        strip.paste(hello(f), (W * f, 0))
    joined = Image.new("RGBA", (220 * FRAMES, 88))
    for f in range(FRAMES):
        joined.paste(connect(f), (220 * f, 0))
    for name, im in (("hello", strip), ("csv", csv_icon()), ("terminal", terminal()), ("connect", joined), ("tools", tools())):
        im.quantize(64).save(OUT / f"{name}.png", optimize=True)


if __name__ == "__main__":
    main()
