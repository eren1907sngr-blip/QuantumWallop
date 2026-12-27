"""The mascot's wardrobe: a suit for work and teddy-bear pajamas, in one version for each season.

``wearing(outfit)`` dresses everything that ``draw_mascot`` draws inside the block.
"""
from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import draw_mascot as m
from PIL import ImageDraw

Draw = ImageDraw.ImageDraw
CX, R = m.CX, m.R
BEAR, BEAR_LIGHT, BEAR_DARK = "#b9814f", "#f0cfa0", "#4a2f1d"


@dataclass(frozen=True)
class Outfit:
    """Colours and extras of one outfit."""

    cloth: str
    shade: str
    fold: str
    feet: str
    tie: str | None = None  # set for suits; pajamas carry the bear instead
    extra: str = ""  # winter: beanie + scarf, spring: flower, summer: straw hat + shades, autumn: cap + scarf
    short: bool = False  # short sleeves and legs
    nightcap: str = "#5b6cff"


WARDROBE = {
    "suit-winter": Outfit("#4a5fa5", "#33457f", "#25335f", "#8a5a3c", tie="#ff5a63", extra="winter"),
    "suit-spring": Outfit("#9db4e8", "#7690cc", "#5a72ad", "#c98a5b", tie="#ff8fb8", extra="spring"),
    "suit-summer": Outfit("#ecd6a4", "#d1b67d", "#a98d57", "#a8693f", tie="#ff8a3d", extra="summer"),
    "suit-autumn": Outfit("#a8693f", "#85502e", "#623920", "#d39a5e", tie="#ffc93c", extra="autumn"),
    "pajama-winter": Outfit("#e2606c", "#c04653", "#fff1e6", "#fff1e6", nightcap="#e2606c"),
    "pajama-spring": Outfit("#ffc2d6", "#e89ab5", "#ffffff", "#ffffff", nightcap="#ff9cc0"),
    "pajama-summer": Outfit("#ffe07a", "#e6bf4e", "#ffffff", "#7fd4ff", short=True, nightcap="#ffd24a"),
    "pajama-autumn": Outfit("#f2a35e", "#d18142", "#fff1e6", "#fff1e6", nightcap="#f2a35e"),
}


def _body(d: Draw, cy: int, o: Outfit) -> None:
    """Jacket or pajama top over the lower half of the body."""
    for y in range(7, R + 1):
        half = int(math.sqrt((R + .3) ** 2 - y * y))
        shirt = 11 - y if o.tie else 0  # the V of the shirt gets narrower downwards
        for x in range(-half, half + 1):
            at = x if x < 0 else x - 1  # the middle is two pixels wide, like the face
            side = -at - 1 if at < 0 else at
            col = o.cloth if x < 5 else o.shade
            if o.tie and side <= shirt:
                col = m.WHITE if side < shirt else o.fold
            elif not o.tie and y == 7:
                col = o.fold  # the hem of the pajamas
            d.point((CX + x, cy + y), fill=col)
    if o.tie:
        d.line((CX - 2, cy + 7, CX + 1, cy + 7), fill=o.tie)
        d.rectangle((CX - 1, cy + 8, CX, cy + 11), fill=o.tie)
    else:  # a bear's face on the chest
        d.point([(CX - 3, cy + 7), (CX + 2, cy + 7)], fill=BEAR)
        d.rectangle((CX - 3, cy + 8, CX + 2, cy + 10), fill=BEAR)
        d.line((CX - 2, cy + 11, CX + 1, cy + 11), fill=BEAR)
        d.point([(CX - 2, cy + 8), (CX + 1, cy + 8)], fill=BEAR_DARK)
        d.rectangle((CX - 1, cy + 9, CX, cy + 10), fill=BEAR_LIGHT)
        d.line((CX - 1, cy + 9, CX, cy + 9), fill=BEAR_DARK)


def _extras(d: Draw, cy: int, kind: str) -> None:
    """Hats and scarves."""
    if kind in ("winter", "autumn"):
        wool, dark = ("#ff5a63", "#c93a48") if kind == "winter" else ("#ffc93c", "#dba520")
        for y, half in ((5, 11), (6, 10)):
            d.line((CX - half, cy + y, CX + half, cy + y), fill=wool)
            d.point([(CX + x, cy + y) for x in range(-half + y % 2, half, 4)], fill=dark)
        d.rectangle((CX + 5, cy + 7, CX + 7, cy + 11), fill=wool)
        d.line((CX + 5, cy + 9, CX + 7, cy + 9), fill=dark)
    if kind == "winter":
        for j, half in enumerate((9, 8, 7, 5)):
            d.line((CX - half, cy - 10 - j, CX + half - 1, cy - 10 - j), fill="#ff5a63")
        d.rectangle((CX - 10, cy - 9, CX + 9, cy - 8), fill=m.WHITE)
        d.rectangle((CX - 2, cy - 16, CX + 1, cy - 14), fill=m.WHITE)
    elif kind == "autumn":
        for j, half in enumerate((10, 10, 8, 5)):
            d.line((CX - half, cy - 9 - j, CX + half - 1, cy - 9 - j), fill="#85502e")
        d.line((CX + 2, cy - 8, CX + 13, cy - 8), fill="#623920")
        d.line((CX + 5, cy - 9, CX + 12, cy - 9), fill="#a8693f")
    elif kind == "summer":
        d.rectangle((CX - 7, cy - 14, CX + 6, cy - 10), fill="#ffe3a0")
        d.line((CX - 6, cy - 15, CX + 5, cy - 15), fill="#ffe3a0")
        d.line((CX - 7, cy - 10, CX + 6, cy - 10), fill="#ff8a3d")
        d.rectangle((CX - 13, cy - 9, CX + 12, cy - 8), fill="#f2c872")
    elif kind == "spring":
        x, y = CX + 6, cy - 11
        d.point([(x, y - 2), (x, y + 2), (x - 2, y), (x + 2, y)], fill="#ff8fb8")
        d.rectangle((x - 1, y - 1, x + 1, y + 1), fill="#ff8fb8")
        d.point((x, y), fill="#ffc93c")
        d.point([(x - 3, y + 2), (x - 4, y + 2), (x - 3, y + 3)], fill="#4be38a")


def _teddy(d: Draw, x: int, y: int) -> None:
    """A plush bear held at (x, y)."""
    d.rectangle((x - 3, y - 6, x - 2, y - 5), fill=BEAR)
    d.rectangle((x + 1, y - 6, x + 2, y - 5), fill=BEAR)
    d.rectangle((x - 3, y - 5, x + 2, y - 1), fill=BEAR)
    d.point([(x - 2, y - 4), (x + 1, y - 4)], fill=BEAR_DARK)
    d.rectangle((x - 1, y - 3, x, y - 2), fill=BEAR_LIGHT)
    d.line((x - 1, y - 3, x, y - 3), fill=BEAR_DARK)
    d.rectangle((x - 2, y, x + 1, y + 3), fill=BEAR)
    d.rectangle((x - 1, y + 1, x, y + 2), fill=BEAR_LIGHT)
    d.point([(x - 3, y + 1), (x + 2, y + 1), (x - 3, y + 4), (x - 2, y + 4), (x + 1, y + 4), (x + 2, y + 4)], fill=BEAR)


def leg(d: Draw, x: int, top: int, foot: int, toes: tuple[int, int], o: Outfit | None) -> None:
    """One leg of the walk: ``toes`` is the span of the foot."""
    d.rectangle((x, top, x + 1, foot), fill=m.WHITE)
    if o:
        d.rectangle((x, top, x + 1, foot - (5 if o.short else 2)), fill=o.shade)
    d.rectangle((toes[0], foot - 1, toes[1], foot), fill=o.feet if o else m.WHITE)
    if not o:
        d.line((toes[0], foot, toes[1], foot), fill=m.LIMB_SHADE)


@contextmanager
def wearing(o: Outfit) -> Iterator[None]:
    """Dresses what ``draw_mascot`` draws inside the block."""
    body, limb, eyes, legs = m.body, m.limb, m.eyes, m.legs

    def new_body(d: Draw, cy: int, pal: tuple[str, ...]) -> None:
        body(d, cy, pal)
        _body(d, cy, o)
        _extras(d, cy, o.extra)

    def new_limb(d: Draw, pts: list[tuple[int, int]], hand: bool = True) -> None:
        limb(d, pts, hand)
        (x0, y0), (x1, y1) = pts[-2:]
        if o.short:
            d.line(pts[:2], fill=o.cloth, width=2)
        else:
            d.line(pts[:-1], fill=o.cloth, width=2)
            d.line((x0, y0, (x0 + x1) // 2, (y0 + y1) // 2), fill=o.cloth, width=2)
        if not o.tie and pts[0][0] < CX:
            _teddy(d, x1, y1)

    def new_eyes(d: Draw, cy: int, kind: str, dx: int = 0, dy: int = 0) -> None:
        eyes(d, cy, kind, dx, dy)
        if o.extra == "summer" and kind != "happy":  # sunglasses
            for x in (CX - 8, CX + 2):
                d.rectangle((x, cy - 5, x + 5, cy - 1), fill=m.INK)
                d.line((x + 1, cy - 2, x + 3, cy - 4), fill="#4a6a78")
            d.line((CX - 11, cy - 5, CX + 10, cy - 5), fill=m.INK)

    def new_legs(d: Draw, cy: int, ground: int, tuck: int = 0) -> None:
        for x, s in ((CX - 6, -1), (CX + 5, 1)):
            leg(d, x, cy + R - 2, ground - tuck, (x - (2 if s < 0 else 0), x + (1 if s < 0 else 3)), o)

    m.body, m.limb, m.eyes, m.legs = new_body, new_limb, new_eyes, new_legs
    try:
        yield
    finally:
        m.body, m.limb, m.eyes, m.legs = body, limb, eyes, legs
