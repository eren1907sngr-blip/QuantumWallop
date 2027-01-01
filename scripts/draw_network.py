"""Draw the pixel art of the website's "On your own servers" picture: ``site/assets/network.png``.

Laptop, phone, tablet, cloud and server on one 170 x 118 canvas. The page shows it at a whole-number scale
and adds the arrows and the label on top as SVG (see ``.network`` in ``site/index.html``)::

    python scripts/draw_network.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter

INK, SCREEN = "#05292b", "#eef3f3"
OUT = Path(__file__).resolve().parents[1] / "site" / "assets" / "network.png"


def cloud(size: tuple[int, int]) -> Image.Image:
    """A white cloud with a one-pixel outline, made of overlapping circles."""
    mask = Image.new("L", size)
    d = ImageDraw.Draw(mask)
    for x, y, r in [(53, 62, 11), (60, 52, 11), (76, 50, 12), (92, 54, 12), (99, 66, 10), (91, 75, 10), (75, 75, 11), (59, 73, 11)]:
        d.ellipse((x - r, y - r, x + r, y + r), fill=255)
    d.rectangle((55, 50, 96, 76), fill=255)
    inner = mask.filter(ImageFilter.MinFilter(3))
    art = Image.new("RGBA", size)
    art.paste(INK, mask=ImageChops.subtract(mask, inner))
    art.paste("#ffffff", mask=inner)
    return art


def draw() -> Image.Image:
    """The whole canvas."""
    im = Image.new("RGBA", (170, 118))
    im.alpha_composite(cloud(im.size))
    d = ImageDraw.Draw(im)
    # laptop
    d.rectangle((6, 2, 33, 22), fill=INK)
    d.rectangle((8, 4, 31, 19), fill=SCREEN)
    d.polygon([(5, 23), (34, 23), (38, 30), (1, 30)], fill=INK)
    d.rectangle((1, 30, 38, 31), fill=INK)
    for y, (a, b) in {25: (7, 32), 27: (6, 33)}.items():
        for x in range(a, b + 1, 2):
            d.point((x, y), fill="#5d7a7c")
    d.rectangle((16, 29, 23, 29), fill="#5d7a7c")
    # phone and tablet
    d.rectangle((3, 49, 16, 75), fill=INK)
    d.rectangle((4, 51, 15, 72), fill=SCREEN)
    d.line((8, 74, 11, 74), fill="#5d7a7c")
    d.rectangle((3, 94, 34, 115), fill=INK)
    d.rectangle((5, 96, 32, 113), fill=SCREEN)
    # server: front, side and top of a tower
    front, side, top = [(135, 46), (150, 50), (150, 84), (135, 80)], [(150, 50), (168, 37), (168, 70), (150, 84)], [(135, 46), (152, 33), (168, 37), (150, 50)]
    d.polygon(side, fill="#8fa9ab", outline=INK)
    d.polygon(top, fill="#eef3f3", outline=INK)
    d.polygon(front, fill="#cfdcdd", outline=INK)
    for x in range(151, 168):  # the side darkens towards the bottom
        y = 84 - round((x - 150) * 14 / 18)
        d.line((x, y - 9, x, y - 2), fill="#7a9698")
    for y in (53, 57, 61):  # drive slots follow the slope of the front
        for x in range(138, 148):
            d.point((x, y + (x - 138) // 4), fill=INK)
            d.point((x, y + 1 + (x - 138) // 4), fill="#f7fafa")
    d.rectangle((145, 76, 146, 77), fill="#02d0d5")
    d.rectangle((142, 83, 143, 87), fill=INK)  # network plug
    d.rectangle((135, 87, 150, 90), fill=INK)
    d.rectangle((136, 88, 149, 89), fill="#cfdcdd")
    d.rectangle((141, 86, 144, 91), fill=INK)
    d.rectangle((142, 87, 143, 90), fill="#02d0d5")
    return im


if __name__ == "__main__":
    draw().save(OUT, optimize=True)
    print(OUT.name, OUT.stat().st_size, "bytes")
