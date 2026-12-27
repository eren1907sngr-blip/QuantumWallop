"""Draws the files of the full-screen mascot page (``assets/mascot-pet``): sprite sheets (plain and in a suit) and app icons.

Usage: python scripts/build_pet_assets.py   (needs Pillow)
Each sheet has the rows of ``draw_mascot.py`` plus one for walking and one for falling asleep
(played once; the page plays it backwards for waking up).
"""
from __future__ import annotations

import math
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import draw_mascot as m  # noqa: E402

OUT = Path(__file__).parents[1] / "assets" / "mascot-pet"
GROUND = "#062a33"


SUIT = ("#4a5fa5", "#33457f", "#25335f")  # cloth, shade, fold
TIE, SHOE = "#ff5a63", "#8a5a3c"


@contextmanager
def suited() -> Iterator[None]:
    """Dresses whatever ``draw_mascot`` draws inside the block in a suit and tie."""
    body, limb, legs = m.body, m.limb, m.legs

    def suit_body(d: ImageDraw.ImageDraw, cy: int, pal: tuple[str, ...]) -> None:
        body(d, cy, pal)
        for y in range(7, m.R + 1):
            half = int(math.sqrt((m.R + .3) ** 2 - y * y))
            shirt = 11 - y  # the V of the shirt gets narrower downwards
            for x in range(-half, half + 1):
                at = x if x < 0 else x - 1  # the middle is two pixels wide, like the face
                side = -at - 1 if at < 0 else at
                if side < shirt:
                    col = m.WHITE
                elif side == shirt:
                    col = SUIT[2]  # lapel
                else:
                    col = SUIT[0] if x < 5 else SUIT[1]
                d.point((m.CX + x, cy + y), fill=col)
        d.line((m.CX - 2, cy + 7, m.CX + 1, cy + 7), fill=TIE)
        d.rectangle((m.CX - 1, cy + 8, m.CX, cy + 11), fill=TIE)

    def suit_limb(d: ImageDraw.ImageDraw, pts: list[tuple[int, int]], hand: bool = True) -> None:
        limb(d, pts, hand)
        d.line(pts[:-1], fill=SUIT[0], width=2)
        (x0, y0), (x1, y1) = pts[-2:]
        d.line((x0, y0, (x0 + x1) // 2, (y0 + y1) // 2), fill=SUIT[0], width=2)

    def suit_legs(d: ImageDraw.ImageDraw, cy: int, ground: int, tuck: int = 0) -> None:
        legs(d, cy, ground, tuck)
        dress_legs(d, cy, ground - tuck)

    m.body, m.limb, m.legs = suit_body, suit_limb, suit_legs
    try:
        yield
    finally:
        m.body, m.limb, m.legs = body, limb, legs


def dress_legs(d: ImageDraw.ImageDraw, cy: int, foot: int) -> None:
    """Trousers and shoes over the two standing legs."""
    for x, s in ((m.CX - 6, -1), (m.CX + 5, 1)):
        d.rectangle((x, cy + m.R - 2, x + 1, foot - 2), fill=SUIT[1])
        d.rectangle((x - (2 if s < 0 else 0), foot - 1, x + (1 if s < 0 else 3), foot), fill=SHOE)


def walk(f: int, suit: bool = False) -> Image.Image:
    """Frame ``f`` of the walk (towards the right; the page mirrors it for the left)."""
    im, _ = m.layer()
    ch, d = m.layer()
    top, p = m.layer()
    step = (f // 4) % 4  # left foot up, both down, right foot up, both down
    cy = m.CY - (1 if step in (0, 2) else 0)
    for x, lifted in ((m.CX - 6, step == 0), (m.CX + 5, step == 2)):
        foot = 51 - (3 if lifted else 0)
        ahead = 1 if lifted else 0
        d.rectangle((x + ahead, cy + m.R - 2, x + 1 + ahead, foot), fill=SUIT[1] if suit else m.WHITE)
        d.rectangle((x + ahead, foot - 1, x + 3 + ahead, foot), fill=SHOE if suit else m.WHITE)
        d.line((x + ahead, foot, x + 3 + ahead, foot), fill=SHOE if suit else m.LIMB_SHADE)
    m.body(d, cy, m.TEAL)
    m.eyes(d, cy, "shut" if f in (20, 21, 22) else "open", dx=2)
    d.point([(m.CX - 1, cy + 3), (m.CX + 4, cy + 3)], fill=m.INK)
    d.line((m.CX, cy + 4, m.CX + 3, cy + 4), fill=m.INK)
    swing = {0: 2, 1: 0, 2: -2, 3: 0}[step]
    m.limb(p, [(m.CX - 11, cy + 4), (m.CX - 14, cy + 8), (m.CX - 14 + swing, cy + 11)])
    m.limb(p, [(m.CX + 11, cy + 4), (m.CX + 14, cy + 8), (m.CX + 14 - swing, cy + 11)])
    m.rings(im, f, 2, m.CY, False)
    im.alpha_composite(m.outlined(ch))
    im.alpha_composite(m.outlined(top))
    return im


def drowse(f: int) -> Image.Image:
    """Frame ``f`` of falling asleep: a yawn with a stretch, heavy eyes, then the nightcap drops on."""
    im, _ = m.layer()
    ch, d = m.layer()
    top, p = m.layer()
    yawn = math.sin(math.pi * min(1.0, max(0.0, (f - 2) / 18)))  # 0, wide open at frame 11, 0 again at 20
    sink = min(1.0, max(0.0, (f - 20) / 14))
    cy = m.CY - round(yawn) + round(4 * sink)
    m.legs(d, cy, 51)
    m.body(d, cy, m.TEAL)
    if f < 2:
        m.eyes(d, cy, "open")
    elif f < 20:
        m.eyes(d, cy, "shut")
    else:
        m.eyes(d, cy, "low" if f < 27 or 29 <= f < 33 else "shut")
    if yawn > .3:
        wide = 1 + round(yawn)
        d.rectangle((m.CX - wide, cy + 3, m.CX + wide - 1, cy + 3 + round(4 * yawn)), fill=m.INK)
        if yawn > .8:
            d.line((m.CX - 1, cy + 7, m.CX, cy + 7), fill="#ff7d8c")
    elif f < 34:
        d.line((m.CX - 2, cy + 4, m.CX + 1, cy + 4), fill=m.INK)
    else:
        d.rectangle((m.CX - 1, cy + 4, m.CX, cy + 5), fill=m.INK)
    for s in (-1, 1):  # arms go up with the yawn and hang when it dozes off
        hand = (m.CX + s * round(16 + yawn - 2 * sink), cy + round(10 - 18 * yawn + 2 * sink))
        elbow = (m.CX + s * round(15 + yawn - sink), cy + round(8 - 9 * yawn + sink))
        m.limb(p, [(m.CX + s * 11, cy + 4 - round(2 * yawn)), elbow, hand])
    if f >= 34:
        drop = max(0, round(12 * (1 - (f - 34) / 8)))
        y = cy - drop
        for j in range(8):
            p.line((m.CX - 7 + j, y - 11 - j, m.CX + 7 - j // 3, y - 11 - j), fill="#5b6cff")
        p.line((m.CX + 5, y - 18, m.CX + 11, y - 15), fill="#5b6cff", width=2)
        p.rectangle((m.CX - 9, y - 11, m.CX + 8, y - 9), fill=m.WHITE)
        p.rectangle((m.CX + 10, y - 15, m.CX + 12, y - 13), fill=m.WHITE)
    m.rings(im, f, 1, m.CY + round(4 * sink), f >= 30)
    im.alpha_composite(m.outlined(ch))
    im.alpha_composite(m.outlined(top))
    return im


def icon(size: int, share: float) -> Image.Image:
    """The waving mascot on the app's ground colour; ``share`` is its width in the square."""
    sprite = m.draw("idle", 29)
    sprite = sprite.crop(sprite.getbbox())
    zoom = max(1, int(size * share // sprite.width))
    big = sprite.resize((sprite.width * zoom, sprite.height * zoom), Image.Resampling.NEAREST)
    im = Image.new("RGBA", (size, size), GROUND)
    im.alpha_composite(big, ((size - big.width) // 2, (size - big.height) // 2))
    return im.convert("RGB")


def sheet(suit: bool) -> Image.Image:
    """Every pose, one row each: the states of ``draw_mascot``, then walk and drowse."""
    rows = [[m.draw(s, f) for f in range(m.N)] for s in m.STATES]
    rows += [[walk(f, suit) for f in range(m.N)], [drowse(f) for f in range(m.N)]]
    im = Image.new("RGBA", (m.W * m.N, m.H * len(rows)), (0, 0, 0, 0))
    for r, frames in enumerate(rows):
        for f, frame in enumerate(frames):
            im.paste(frame, (f * m.W, r * m.H))
    return im


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sheet(False).save(OUT / "sprites.png", optimize=True)
    with suited():
        sheet(True).save(OUT / "sprites-suit.png", optimize=True)
    for size, share in ((180, .95), (192, .92), (512, .92)):
        icon(size, share).save(OUT / f"icon-{size}.png", optimize=True)
    icon(512, .66).save(OUT / "icon-maskable-512.png", optimize=True)


if __name__ == "__main__":
    main()
