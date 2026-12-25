"""Draws the files of the full-screen mascot page (``assets/mascot-pet``): sprite sheet and app icons.

Usage: python scripts/build_pet_assets.py   (needs Pillow)
The sheet has the rows of ``draw_mascot.py`` plus one for walking.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import draw_mascot as m  # noqa: E402

OUT = Path(__file__).parents[1] / "assets" / "mascot-pet"
GROUND = "#062a33"


def walk(f: int) -> Image.Image:
    """Frame ``f`` of the walk (towards the right; the page mirrors it for the left)."""
    im, _ = m.layer()
    ch, d = m.layer()
    top, p = m.layer()
    step = (f // 4) % 4  # left foot up, both down, right foot up, both down
    cy = m.CY - (1 if step in (0, 2) else 0)
    for x, lifted in ((m.CX - 6, step == 0), (m.CX + 5, step == 2)):
        foot = 51 - (3 if lifted else 0)
        ahead = 1 if lifted else 0
        d.rectangle((x + ahead, cy + m.R - 2, x + 1 + ahead, foot), fill=m.WHITE)
        d.rectangle((x + ahead, foot - 1, x + 3 + ahead, foot), fill=m.WHITE)
        d.line((x + ahead, foot, x + 3 + ahead, foot), fill=m.LIMB_SHADE)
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


def icon(size: int, share: float) -> Image.Image:
    """The waving mascot on the app's ground colour; ``share`` is its width in the square."""
    sprite = m.draw("idle", 29)
    sprite = sprite.crop(sprite.getbbox())
    zoom = max(1, int(size * share // sprite.width))
    big = sprite.resize((sprite.width * zoom, sprite.height * zoom), Image.Resampling.NEAREST)
    im = Image.new("RGBA", (size, size), GROUND)
    im.alpha_composite(big, ((size - big.width) // 2, (size - big.height) // 2))
    return im.convert("RGB")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [[m.draw(s, f) for f in range(m.N)] for s in m.STATES] + [[walk(f) for f in range(m.N)]]
    sheet = Image.new("RGBA", (m.W * m.N, m.H * len(rows)), (0, 0, 0, 0))
    for r, frames in enumerate(rows):
        for f, frame in enumerate(frames):
            sheet.paste(frame, (f * m.W, r * m.H))
    sheet.save(OUT / "sprites.png", optimize=True)
    for size, share in ((180, .95), (192, .92), (512, .92)):
        icon(size, share).save(OUT / f"icon-{size}.png", optimize=True)
    icon(512, .66).save(OUT / "icon-maskable-512.png", optimize=True)


if __name__ == "__main__":
    main()
