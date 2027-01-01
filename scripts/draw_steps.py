"""Draw the four steps of the website's "How the circuit works" section as inline SVG.

Transaction, four numbers, circuit and score. Writes them between the ``steps`` comments of ``site/index.html``::

    python scripts/draw_steps.py
"""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw

INK, TEAL, WHITE = "#05292b", "#02d0d5", "#ffffff"
PAGE = Path(__file__).resolve().parents[1] / "site" / "index.html"
START, END = "<!-- steps: scripts/draw_steps.py -->", "<!-- /steps -->"


def paths(im: Image.Image, unit: int) -> str:
    """One SVG path per colour, made of horizontal runs of pixels."""
    runs: dict[tuple[int, ...], str] = {}
    for y in range(im.height):
        x = 0
        while x < im.width:
            color, start = im.getpixel((x, y)), x
            while x < im.width and im.getpixel((x, y)) == color:
                x += 1
            if color[3]:
                w = (x - start) * unit
                runs[color] = runs.get(color, "") + f"M{start * unit} {y * unit}h{w}v{unit}h-{w}z"
    return "".join(f'<path fill="#{r:02x}{g:02x}{b:02x}" shape-rendering="crispEdges" d="{d}"/>' for (r, g, b, _), d in runs.items())


def svg(width: int, height: int, label: str, body: str) -> str:
    """An inline picture at its natural size."""
    return f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{label}" fill="none" stroke-width="0">{body}</svg>'


def document() -> str:
    """A receipt with a folded corner, a shopping cart and three lines."""
    im = Image.new("RGBA", (30, 36))
    d = ImageDraw.Draw(im)
    for inset, color in ((0, INK), (1, WHITE)):
        a, b, c, e = inset, inset, 29 - inset, 35 - inset
        for i in range(3):
            d.rectangle((a + 2 - i, b + i, c - 2 + i, e - i), fill=color)
    d.rectangle((22, 0, 29, 7), fill=(0, 0, 0, 0))
    for i in range(7):  # folded corner
        d.line((22, i + 1, 22 + i, i + 1), fill=TEAL)
        d.point((22 + i, i), fill=INK)
        d.point((23 + i, i + 1), fill=INK)
    d.line((22, 0, 22, 8), fill=INK)
    d.line((22, 8, 29, 8), fill=INK)
    for points in ([(6, 6), (8, 6), (10, 12), (16, 12)], [(8, 8), (17, 8), (16, 12)]):  # cart
        d.line(points, fill=INK)
    d.rectangle((10, 14, 11, 15), fill=INK)
    d.rectangle((15, 14, 16, 15), fill=INK)
    for y, end in ((20, 24), (24, 24), (28, 19)):
        d.line((5, y, end, y), fill=INK)
    return svg(180, 216, "A transaction", paths(im, 6))


def numbers() -> str:
    """Four tiles, x1 to x4."""
    im = Image.new("RGBA", (32, 32))
    d = ImageDraw.Draw(im)
    text = ""
    for i in range(4):
        x, y = i % 2 * 18, i // 2 * 18
        for inset, color in ((0, INK), (1, TEAL)):
            a, b, c, e = x + inset, y + inset, x + 13 - inset, y + 13 - inset
            d.rectangle((a + 1, b, c - 1, e), fill=color)
            d.rectangle((a, b + 1, c, e - 1), fill=color)
        text += f'<text x="{x * 6 + 42}" y="{y * 6 + 50}" text-anchor="middle">x<tspan dy="6" font-size="18">{i + 1}</tspan></text>'
    return svg(192, 192, "Four numbers, x1 to x4", paths(im, 6) + text)


def circuit() -> str:
    """Four qubit lines with rotations and links, in a dashed frame marked "Repeat twice"."""
    lines = (52, 106, 160, 214)
    out = f'<rect x="50" y="2" width="412" height="268" rx="22" stroke="{INK}" stroke-width="2.5" stroke-dasharray="12 9"/>'
    out += f'<rect x="164" y="255" width="184" height="30" fill="{WHITE}"/><text x="256" y="278" text-anchor="middle">Repeat twice</text>'
    out += f'<path d="{"".join(f"M50 {y}H448" for y in lines)}M202 52v54M282 160v54" stroke="{INK}" stroke-width="4"/>'
    for i, y in enumerate(lines):
        out += f'<text x="2" y="{y + 6}" font-weight="500">q<tspan dy="5" font-size="17">{i}</tspan></text>'
    for x, y in ((116, 52), (374, 52), (116, 160), (374, 160)):
        out += f'<rect x="{x - 26}" y="{y - 22}" width="52" height="44" fill="{TEAL}" stroke="{INK}" stroke-width="4"/><text x="{x}" y="{y + 9}" text-anchor="middle">R</text>'
    for x, y in ((202, 52), (282, 160)):
        out += f'<rect x="{x - 9}" y="{y - 9}" width="18" height="18" fill="{INK}"/><circle cx="{x}" cy="{y + 54}" r="20" fill="{WHITE}" stroke="{INK}" stroke-width="4"/>'
        out += f'<path d="M{x - 9} {y + 54}h18M{x} {y + 45}v18" stroke="{INK}" stroke-width="3"/>'
    return svg(464, 288, "Four qubit lines. Rotations and links between qubits, repeated twice", out)


def gauge() -> str:
    """A half-round dial, its high end teal, the needle towards it."""
    im = Image.new("RGBA", (41, 24))
    d = ImageDraw.Draw(im)
    for y in range(21):
        for x in range(41):
            r, angle = math.hypot(x - 20, 20 - y), math.degrees(math.atan2(20 - y, x - 20))
            if r <= 20.3:
                d.point((x, y), fill=INK if r > 19.2 or y == 20 else TEAL if r > 15.3 and angle < 58 else WHITE)
    for angle in (26, 58, 90, 122, 154):
        a = math.radians(angle)
        d.line((round(20 + 16.8 * math.cos(a)), round(20 - 16.8 * math.sin(a)), round(20 + 19 * math.cos(a)), round(20 - 19 * math.sin(a))), fill=INK)
    d.ellipse((17, 17, 23, 23), fill=INK)
    d.ellipse((18, 18, 22, 22), fill=TEAL)
    needle = f'<path d="M134 109L181 62" stroke="{INK}" stroke-width="7"/>'
    return svg(246, 144, "A dial pointing to high risk", paths(im, 6) + needle)


def steps() -> str:
    """The list for the page."""
    items = (("Transaction", document(), ""), ("Four numbers", numbers(), ""), ("Quantum circuit", circuit(), ""), ("Measurement", gauge(), "<b>Fraud risk score</b>"))
    return "\n".join(f"      <li><h3>{name}</h3>{picture}{note}</li>" for name, picture, note in items)


if __name__ == "__main__":
    page = PAGE.read_text()
    before, rest = page.split(START)
    PAGE.write_text(before + START + "\n" + steps() + "\n      " + END + rest.split(END)[1])
    print(len(steps()), "characters")
