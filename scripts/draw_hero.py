"""Draw the pixel art at the top of the website: ``site/assets/hero.png``.

Payments go into the quantum circuit under the mascot and come out ranked, the riskiest one (dark) first.
One 182 x 110 canvas on a transparent ground, shown enlarged with sharp pixels::

    python scripts/draw_hero.py
"""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw

INK, TEAL, SHADE, WHITE = "#05292b", "#02d0d5", "#00a9ae", "#ffffff"
OUT = Path(__file__).resolve().parents[1] / "site" / "assets" / "hero.png"
CX, CY = 86, 32  # middle of the mascot


def box(d: ImageDraw.ImageDraw, x0: int, y0: int, x1: int, y1: int, fill: str, cut: int = 2) -> None:
    """A box with stepped corners and an ink outline, thicker below and on the right."""
    def shape(a: int, b: int, c: int, e: int, k: int, color: str) -> None:
        for i in range(k + 1):
            d.rectangle((a + k - i, b + i, c - k + i, e - i), fill=color)
    shape(x0, y0, x1, y1, cut, INK)
    shape(x0 + 1, y0 + 1, x1 - 2, y1 - 2, cut - 1, fill)


def card(d: ImageDraw.ImageDraw, x: int, y: int, width: int, *, risky: bool = False, short: bool = False) -> None:
    """A payment card: chip and two or three lines of text."""
    ground, mark = (INK, WHITE) if risky else (WHITE, INK)
    box(d, x, y, x + width, y + 17, ground)
    d.rectangle((x + 4, y + 4, x + 10, y + 8), fill=mark)
    for px, py in [(4, 4), (10, 4), (4, 8), (10, 8), (6, 5), (6, 7), (8, 5), (8, 7)]:
        d.point((x + px, y + py), fill=ground)
    end = x + width - 5
    d.line((x + 15, y + 5, end, y + 5), fill=mark)
    d.line((x + 15, y + 8, end - (6 if short else 0), y + 8), fill=mark)


def orbit(d: ImageDraw.ImageDraw, tilt: float, start: float = 0, stop: float = 360) -> None:
    """Part of an orbit around the mascot, two pixels wide."""
    for i in range(int(start * 4), int(stop * 4)):
        t, a = math.radians(i / 4), math.radians(tilt)
        u, v = 12 * math.cos(t), 30 * math.sin(t)
        x, y = round(CX + u * math.cos(a) - v * math.sin(a)), round(CY + u * math.sin(a) + v * math.cos(a))
        d.rectangle((x, y, x + 1, y + 1), fill=WHITE)


def mascot(d: ImageDraw.ImageDraw) -> None:
    """The smiling atom, one orbit passing in front of it."""
    for tilt in (0, 60, 120):
        orbit(d, tilt)
    d.ellipse((CX - 15, CY - 15, CX + 16, CY + 16), fill=INK)
    d.ellipse((CX - 14, CY - 14, CX + 15, CY + 15), fill=SHADE)
    d.ellipse((CX - 14, CY - 14, CX + 13, CY + 13), fill=TEAL)
    orbit(d, 60, -90, 90)
    for x in (-7, 4):  # eyes
        d.rectangle((CX + x, CY - 4, CX + x + 3, CY), fill=INK)
        d.rectangle((CX + x, CY - 4, CX + x + 1, CY - 3), fill=WHITE)
    for i, (a, b) in enumerate([(-4, 5), (-4, 5), (-3, 4), (-1, 2)]):  # smile
        d.line((CX + a, CY + 3 + i, CX + b, CY + 3 + i), fill=INK)
    d.line((CX - 1, CY + 5, CX + 2, CY + 5), fill=TEAL)
    for x, y in [(-10, -5), (-9, -7), (-8, -8), (-7, -9), (-5, -10)]:  # shine
        d.rectangle((CX + x, CY + y, CX + x + 1, CY + y), fill=WHITE)
    for x, y in [(109, 15), (61, 32), (105, 50)]:  # electrons
        d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=INK)
        d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=WHITE)
    for side in (-1, 1):  # joy
        for x0, y0, x1, y1 in [(38, -11, 42, -14), (39, -6, 45, -6), (38, -1, 42, 2)]:
            for o in (0, 1):
                d.line((CX + side * x0, CY + y0 + o, CX + side * x1, CY + y1 + o), fill=WHITE)


def circuit(d: ImageDraw.ImageDraw) -> None:
    """Two qubits: a gate, a link between them, another gate."""
    box(d, 56, 66, 122, 96, WHITE, cut=3)
    d.line((62, 76, 114, 76), fill=INK)
    d.line((62, 86, 114, 86), fill=INK)
    for x, y in [(71, 76), (104, 86)]:
        d.rectangle((x - 5, y - 5, x + 5, y + 5), fill=INK)
        d.rectangle((x - 4, y - 4, x + 4, y + 4), fill=WHITE)
        for row, bits in enumerate(("1001", "1001", "1111", "1001", "1001")):
            for col, bit in enumerate(bits):
                if bit == "1":
                    d.point((x - 1 + col, y - 2 + row), fill=INK)
    d.line((88, 76, 88, 86), fill=INK)
    d.ellipse((86, 74, 90, 78), fill=INK)
    d.ellipse((84, 82, 92, 90), fill=WHITE, outline=INK)
    d.line((88, 82, 88, 90), fill=INK)
    d.line((84, 86, 92, 86), fill=INK)


def draw() -> Image.Image:
    """The whole canvas."""
    im = Image.new("RGBA", (182, 110))
    d = ImageDraw.Draw(im)
    for points in ([(33, 56), (39, 56), (50, 76), (57, 76)], [(33, 80), (57, 80)], [(33, 101), (39, 101), (50, 84), (57, 84)]):
        for o in (0, 1):
            d.line([(x, y + o) for x, y in points], fill=WHITE)
            d.line([(x + o, y) for x, y in points], fill=WHITE)
    d.rectangle((122, 80, 139, 81), fill=WHITE)
    for i in range(5):  # arrow head
        d.rectangle((135 + i, 76 + i, 136 + i, 76 + i), fill=WHITE)
        d.rectangle((135 + i, 85 - i, 136 + i, 85 - i), fill=WHITE)
    mascot(d)
    circuit(d)
    for x, y, short in [(2, 48, False), (0, 70, True), (2, 92, False)]:
        card(d, x, y, 32, short=short)
    for y, risky, short in [(50, True, False), (71, False, True), (92, False, True)]:
        card(d, 144, y, 37, risky=risky, short=short)
    return im


if __name__ == "__main__":
    draw().save(OUT, optimize=True)
    print(OUT.name, OUT.stat().st_size, "bytes")
