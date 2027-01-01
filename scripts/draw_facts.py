"""Draw the two pixel pictures under the circuit steps of the website as inline SVG: five boards and an atom.

Writes them between the ``boards`` and ``atom`` comments of ``site/index.html``::

    python scripts/draw_facts.py
"""

from __future__ import annotations

import math
import re

from draw_steps import INK, PAGE, TEAL, WHITE, paths
from PIL import Image, ImageDraw

DEEP = "#009a9f"
UNIT = 4


def boards() -> Image.Image:
    """Five circuit boards in a stack, seen from the side."""
    im = Image.new("RGBA", (25, 36))
    d = ImageDraw.Draw(im)
    for top in range(28, -1, -7):  # from the bottom up, so each board covers the one below
        for row in range(8):  # a slanted board: the back edge is moved to the right
            left = max(0, 5 - row)
            d.line((left, top + row, left + 19, top + row), fill=TEAL)
            d.point([(left, top + row), (left + 19, top + row)], fill=INK)
        d.line((5, top, 24, top), fill=INK)
        d.line((0, top + 7, 19, top + 7), fill=INK)
        d.line((1, top + 6, 18, top + 6), fill=DEEP)
        d.polygon([(10, top + 2), (15, top + 2), (14, top + 5), (9, top + 5)], fill=INK)
        d.line((11, top + 3, 13, top + 3), fill=WHITE)
        d.line((11, top + 4, 12, top + 4), fill=WHITE)
        d.point([(7, top + 2), (5, top + 3), (7, top + 4), (4, top + 5), (18, top + 2), (20, top + 2), (17, top + 4), (19, top + 3)], fill=WHITE)
    return im


def atom() -> Image.Image:
    """Two crossed orbits, a nucleus and four qubits at the corners."""
    im = Image.new("RGBA", (29, 27))
    for turn in (1, -1):
        for step in range(720):
            t = math.radians(step / 2)
            a, b = 16.2 * math.cos(t), 6.2 * math.sin(t)
            x, y = (a - b) * math.sqrt(.5), (a + b) * math.sqrt(.5) * turn
            im.putpixel((round(14 + max(-14, min(14, x * 1.13))), round(13 + max(-13, min(13, y * 1.05)))), (5, 41, 43, 255))
    d = ImageDraw.Draw(im)
    for x in (0, 25):
        for y in (1, 22):
            d.rectangle((x, y, x + 3, y + 3), fill=TEAL)
            d.rectangle((x + 1, y + 1, x + 2, y + 2), fill=WHITE)
    d.rectangle((11, 11, 17, 15), fill=TEAL)
    d.rectangle((12, 10, 16, 16), fill=TEAL)
    d.point([(11, 11), (17, 11), (11, 15), (17, 15)], fill=DEEP)
    d.line((12, 16, 16, 16), fill=DEEP)
    return im


def main() -> None:
    """Put both pictures into the page."""
    page = PAGE.read_text(encoding="utf-8")
    for name, im in (("boards", boards()), ("atom", atom())):
        w, h = im.width * UNIT, im.height * UNIT
        art = f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" aria-hidden="true">{paths(im, UNIT)}</svg>'
        page = re.sub(rf"(<!-- {name}: scripts/draw_facts.py -->).*?(<!-- /{name} -->)", lambda m, art=art: m[1] + art + m[2], page, flags=re.S)
    PAGE.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
