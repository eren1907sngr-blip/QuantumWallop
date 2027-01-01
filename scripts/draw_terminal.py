"""Draw the pixel computer of the API documentation page: ``assets/api-docs/terminal.png``.

One 106 x 58 canvas that the page shows at three times its size::

    python scripts/draw_terminal.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

INK, TEAL, LIGHT, MID, DARK = "#05292b", "#02d0d5", "#9ff0ec", "#3f8f8f", "#1d5c5e"
OUT = Path(__file__).resolve().parents[1] / "assets" / "api-docs" / "terminal.png"


def sparkle(d: ImageDraw.ImageDraw, x: int, y: int, arm: int) -> None:
    """Four arms around an empty centre."""
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        d.line((x + dx, y + dy, x + dx * arm, y + dy * arm), fill=TEAL)


def draw() -> Image.Image:
    """The whole canvas."""
    im = Image.new("RGBA", (106, 58))
    d = ImageDraw.Draw(im)
    # shadow on the table
    d.rectangle((2, 51, 103, 52), fill="#c5f0ee")
    d.rectangle((9, 53, 96, 54), fill="#9fe3e1")
    d.rectangle((20, 55, 84, 56), fill="#c5f0ee")
    # the case behind the screen, then its foot
    d.polygon([(75, 7), (80, 7), (84, 11), (84, 36), (88, 40), (88, 49), (72, 53)], fill=DARK, outline=INK)
    d.line((79, 10, 79, 36), fill=MID)
    for y in range(40, 49, 2):
        d.line((79, y, 84, y), fill=INK)
    # front frame, tilted back a little
    d.polygon([(30, 7), (75, 7), (72, 46), (25, 46)], fill=TEAL, outline=INK)
    d.line((31, 8, 74, 8), fill=LIGHT)
    d.line((30, 9, 27, 44), fill=LIGHT)
    d.polygon([(34, 12), (70, 12), (68, 41), (30, 41)], fill=INK)
    # keyboard
    d.polygon([(22, 44), (72, 44), (71, 53), (17, 53)], fill=MID, outline=INK)
    d.line((22, 45, 71, 45), fill=LIGHT)
    d.line((20, 48, 70, 48), fill=INK)
    for x in range(22, 68, 4):
        d.point([(x, 50), (x + 1, 50)], fill=LIGHT)
    # prompt and symbol
    for x, y in ((36, 26), (37, 27), (38, 28), (39, 29), (38, 30), (37, 31), (36, 32)):
        d.rectangle((x, y, x + 1, y), fill=TEAL)
    d.rectangle((43, 32, 48, 33), fill=TEAL)
    for turn in (0, 60, 120):
        ring = Image.new("L", (136, 136))
        ImageDraw.Draw(ring).ellipse((48, 4, 88, 132), outline=255, width=8)
        ring = ring.rotate(turn, Image.Resampling.BICUBIC).resize((17, 17), Image.Resampling.BOX)
        im.paste(TEAL, (51, 17), ring.point(lambda v: 255 if v > 105 else 0))
    d.rectangle((58, 24, 60, 26), fill="#ffffff")
    for x, y, arm in ((12, 15, 3), (4, 25, 2), (15, 33, 1), (92, 4, 3), (101, 22, 3)):
        sparkle(d, x, y, arm)
    return im


if __name__ == "__main__":
    draw().save(OUT, optimize=True)
