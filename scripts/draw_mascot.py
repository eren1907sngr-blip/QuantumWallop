"""Draws the QuantumWallop pixel mascot (original artwork) and exports its animations.

Usage: python scripts/draw_mascot.py [output_dir]   (needs Pillow)
Writes one transparent GIF per state, a sprite sheet (PNG + JSON) and an overview GIF.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont

W, H, N, MS = 64, 60, 48, 80  # sprite size, frames per loop, milliseconds per frame
CX, CY, R = 32, 30, 12
INK, WHITE, LIMB_SHADE = "#06141a", "#f2ffff", "#a9cfd2"
TEAL = ("#b5fffa", "#19e3db", "#0fb3b3", "#0a8288")  # highlight, base, shade, deep
RED = ("#ffc2c2", "#ff5a63", "#d93646", "#9c2036")
GREEN, AMBER, SIREN = "#4be38a", "#ffc93c", "#ff3344"
STATES = {
    "idle": ("Idle", 2), "scan": ("Scanning", 2), "alert": ("Fraud alert", 4),
    "clean": ("All clear", 3), "think": ("Thinking", 3), "sleep": ("Sleeping", 1),
}  # label, electron orbits per loop


def layer() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    return im, ImageDraw.Draw(im)


def outlined(im: Image.Image) -> Image.Image:
    """Adds a one-pixel dark outline so shapes stay readable over the rings."""
    a = im.getchannel("A")
    out = Image.new("RGBA", im.size, (0, 0, 0, 0))
    grown = a
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        s = Image.new("L", im.size, 0)
        s.paste(a, (dx, dy))
        grown = ImageChops.lighter(grown, s)
    out.paste(INK, (0, 0), grown)
    out.alpha_composite(im)
    return out


def orbit(t: float, tilt: float, a: float, b: float, cy: float) -> tuple[int, int]:
    c, s = math.cos(tilt), math.sin(tilt)
    x, y = a * math.cos(t), b * math.sin(t)
    return round(CX + x * c - y * s), round(cy + x * s + y * c)


def rings(im: Image.Image, f: int, turns: int, cy: float, dim: bool) -> None:
    d = ImageDraw.Draw(im)
    spec = ((math.pi / 2, 21, 8, "#0fa5a5"), (math.pi / 6, 26, 8, "#0fa5a5"),
            (-math.pi / 6, 26, 8, "#dff5f5"))
    if dim:
        spec = tuple((*s[:3], c) for s, c in zip(spec, ("#0a6a6e", "#0a6a6e", "#7f9ea1"), strict=True))
    for tilt, a, b, col in spec:
        pts: list[tuple[int, int]] = []
        for i in range(720):
            p = orbit(i * math.pi / 360, tilt, a, b, cy)
            if not pts or p != pts[-1]:
                pts.append(p)
        i = 1
        while i < len(pts) - 1:  # drop corner pixels so the line stays one pixel wide
            (x0, y0), (x2, y2) = pts[i - 1], pts[i + 1]
            if abs(x0 - x2) == 1 and abs(y0 - y2) == 1:
                pts.pop(i)
            i += 1
        d.point(pts, fill=col)
    e, ed = layer()
    for k, (tilt, a, b, _) in enumerate(spec):
        x, y = orbit(2 * math.pi * (turns * f / N + k / 3), tilt, a, b, cy)
        ed.rectangle((x - 1, y - 1, x + 1, y + 1), fill=LIMB_SHADE if dim else WHITE)
        ed.point((x + 1, y + 1), fill="#0fb3b3")
    im.alpha_composite(outlined(e))


def body(d: ImageDraw.ImageDraw, cy: int, pal: tuple[str, ...]) -> None:
    for y in range(-R, R + 1):
        for x in range(-R, R + 1):
            if x * x + y * y > (R + .3) ** 2:
                continue
            q = math.hypot(x + 3, y + 3)
            col = pal[1] if q < 11.5 else pal[2] if q < 14.3 else pal[3]
            d.point((CX + x, cy + y), fill=col)
    d.line((CX - 7, cy - 7, CX - 5, cy - 9), fill=pal[0])
    d.point((CX - 8, cy - 5), fill=pal[0])


def limb(d: ImageDraw.ImageDraw, pts: list[tuple[int, int]], hand: bool = True) -> None:
    d.line(pts, fill=WHITE, width=2)
    if hand:
        x, y = pts[-1]
        d.rectangle((x - 1, y - 1, x + 1, y + 1), fill=WHITE)
        d.point((x + 1, y + 1), fill=LIMB_SHADE)


def legs(d: ImageDraw.ImageDraw, cy: int, ground: int, tuck: int = 0) -> None:
    for x, s in ((CX - 6, -1), (CX + 5, 1)):
        foot = ground - tuck
        d.rectangle((x, cy + R - 2, x + 1, foot), fill=WHITE)
        d.rectangle((x - (2 if s < 0 else 0), foot - 1, x + (1 if s < 0 else 3), foot), fill=WHITE)
        d.line((x - (2 if s < 0 else 0), foot, x + (1 if s < 0 else 3), foot), fill=LIMB_SHADE)


def eyes(d: ImageDraw.ImageDraw, cy: int, kind: str, dx: int = 0, dy: int = 0) -> None:
    for x in (CX - 6, CX + 4):
        x, y = x + dx, cy - 4 + dy
        if kind == "open":
            d.rectangle((x, y, x + 2, y + 4), fill=INK)
            d.rectangle((x + 1, y, x + 1, y + 1), fill=WHITE)
        elif kind == "wide":
            d.rectangle((x - 1, y - 1, x + 3, y + 4), fill=WHITE)
            d.rectangle((x + 1, y + 1, x + 2, y + 2), fill=INK)
        elif kind == "shut":
            d.line((x - 1, y + 3, x + 3, y + 3), fill=INK)
        elif kind == "happy":
            d.line((x - 1, y + 3, x + 1, y + 1), fill=INK)
            d.line((x + 1, y + 1, x + 3, y + 3), fill=INK)
        elif kind == "low":
            d.line((x - 1, y + 2, x + 3, y + 2), fill=INK)
            d.point([(x, y + 3), (x + 1, y + 3), (x + 2, y + 3)], fill=INK)


def smile(d: ImageDraw.ImageDraw, cy: int) -> None:
    d.point([(CX - 3, cy + 3), (CX + 2, cy + 3)], fill=INK)
    d.line((CX - 2, cy + 4, CX + 1, cy + 4), fill=INK)


def bitmap(d: ImageDraw.ImageDraw, x: int, y: int, rows: str, col: str) -> None:
    for j, row in enumerate(rows.split("/")):
        for i, c in enumerate(row):
            if c == "#":
                d.point((x + i, y + j), fill=col)


def draw(state: str, f: int) -> Image.Image:
    """Returns frame ``f`` of ``state`` as a transparent RGBA sprite."""
    t = 2 * math.pi * f / N
    im, _ = layer()
    ch, d = layer()       # character
    top, p = layer()      # props in front
    bob = round(.5 - .5 * math.cos(2 * t))
    ground, blink = 51, f in (20, 21, 22)

    if state == "idle":
        cy = CY + bob
        wave = f >= 26
        legs(d, cy, ground)
        body(d, cy, TEAL)
        eyes(d, cy, "shut" if blink else "open")
        smile(d, cy)
        limb(p, [(CX - 11, cy + 4), (CX - 15, cy + 8), (CX - 16, cy + 10)])
        if wave:
            sw = round(2 * math.sin((f - 26) / 22 * 6 * math.pi))
            limb(p, [(CX + 11, cy + 3), (CX + 16, cy), (CX + 17 + sw, cy - 7)])
        else:
            limb(p, [(CX + 11, cy + 4), (CX + 15, cy + 8), (CX + 16, cy + 10)])

    elif state == "scan":
        cy = CY
        sweep = -math.cos(t)
        lx = CX + round(8 * sweep)
        ly = cy + 9 + round(1.5 * math.sin(2 * t))
        legs(d, cy, ground)
        body(d, cy, TEAL)
        eyes(d, cy, "shut" if f in (0, 1) else "open", dx=round(1.5 * sweep), dy=1)
        # transaction slip
        x0, y0 = CX - 13, cy + 4
        p.rectangle((x0, y0, x0 + 26, y0 + 12), fill="#ffeec4")
        for j, (a, b) in enumerate(((10, 5), (7, 4), (12, 5))):
            p.line((x0 + 2, y0 + 3 + 3 * j, x0 + 2 + a, y0 + 3 + 3 * j), fill="#b79a6a")
            p.line((x0 + 24 - b, y0 + 3 + 3 * j, x0 + 24, y0 + 3 + 3 * j), fill="#0fb3b3")
        limb(p, [(CX - 11, cy + 3), (CX - 15, cy + 5), (CX - 14, cy + 9)])
        top = outlined(top)
        # magnifying glass, showing the slip enlarged
        g, q = layer()
        q.rectangle((lx, ly + 6, lx + 1, cy + 18), fill=AMBER)
        limb(q, [(CX + 15, cy + 6), (CX + 18, cy + 12), (CX + 15, cy + 18), (lx + 1, cy + 19)])
        q.ellipse((lx - 6, ly - 6, lx + 6, ly + 6), fill=AMBER)
        q.ellipse((lx - 5, ly - 5, lx + 5, ly + 5), fill="#c9fbf8")
        ink = "#0a8288"
        for y, a, b in ((-3, -2, 3), (-2, -2, 3), (1, -4, 1), (2, -4, 1)):
            q.line((lx + a, ly + y, lx + b, ly + y), fill=ink)
        q.line((lx - 4, ly - 1, lx - 3, ly - 3), fill="#ffffff")
        top.alpha_composite(outlined(g))
        p = ImageDraw.Draw(top)

    elif state == "alert":
        on = (f // 6) % 2 == 0  # about one flash per second
        cy = CY + (1 if on else 0)
        sh = (-1, 0, 1, 0)[f % 4] if on else 0
        legs(d, cy, ground)
        body(d, cy, RED)
        eyes(d, cy, "wide")
        d.rectangle((CX - 2, cy + 3, CX + 1, cy + 6), fill=INK)
        # siren
        p.rectangle((CX - 5, cy - 14, CX + 4, cy - 13), fill=LIMB_SHADE)
        p.rectangle((CX - 4, cy - 18, CX + 3, cy - 15), fill=SIREN if on else "#8e1f30")
        p.rectangle((CX - 3, cy - 19, CX + 2, cy - 19), fill=SIREN if on else "#8e1f30")
        p.line((CX - 2, cy - 17, CX - 2, cy - 16), fill="#ffd5d5" if on else SIREN)
        up = 0 if on else 2
        limb(p, [(CX - 11, cy + 2), (CX - 16, cy - 2), (CX - 17, cy - 10 + up)])
        limb(p, [(CX + 11, cy + 2), (CX + 16, cy - 2), (CX + 17, cy - 10 + up)])
        if on:
            for s in (-1, 1):
                x = CX + s * 8 - (s < 0)
                p.line((x, cy - 17, x + s * 3, cy - 18), fill=AMBER)
                p.line((x, cy - 20, x + s * 2, cy - 22), fill=AMBER)
        for x in (4, 58):
            p.rectangle((x, 20 + up, x + 1, 26 + up), fill=AMBER)
            p.rectangle((x, 28 + up, x + 1, 29 + up), fill=AMBER)
        ch, top = ImageChops.offset(ch, sh, 0), ImageChops.offset(top, sh, 0)

    elif state == "clean":
        hop = max(0.0, math.sin(2 * t))
        up = round(6 * hop)
        cy = CY + 1 - up
        legs(d, cy, ground - up, tuck=1 if up > 3 else 0)
        body(d, cy, TEAL)
        eyes(d, cy, "happy")
        d.rectangle((CX - 3, cy + 2, CX + 2, cy + 3), fill=INK)
        d.rectangle((CX - 2, cy + 4, CX + 1, cy + 5), fill="#ff7d8c")
        d.line((CX - 2, cy + 4, CX + 1, cy + 4), fill=INK)
        for x in (CX - 9, CX + 7):
            d.line((x, cy + 1, x + 1, cy + 1), fill="#ff9fb0")
        limb(p, [(CX - 11, cy + 2), (CX - 16, cy - 2), (CX - 17, cy - 7)])
        limb(p, [(CX + 11, cy + 2), (CX + 15, cy), (CX + 17, cy - 4)])
        bx, by = CX + 19, cy - 11
        p.ellipse((bx - 6, by - 6, bx + 6, by + 6), fill=GREEN)
        for o in (0, 1):
            p.line((bx - 3, by + o, bx - 1, by + 2 + o), fill=INK)
            p.line((bx - 1, by + 2 + o, bx + 3, by - 2 + o), fill=INK)
        for k, (x, y) in enumerate(((7, 14), (14, 6), (6, 36), (57, 40))):
            ph = (f + 12 * k) % 24
            if ph < 12:
                p.point((x, y), fill=AMBER)
                if 3 <= ph < 9:
                    p.point([(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)], fill=AMBER)

    elif state == "think":
        cy = CY + bob
        legs(d, cy, ground)
        body(d, cy, TEAL)
        eyes(d, cy, "shut" if blink else "open", dx=1, dy=-1)
        d.line((CX - 1, cy + 4, CX + 2, cy + 4), fill=INK)
        limb(p, [(CX - 11, cy + 4), (CX - 15, cy + 8), (CX - 16, cy + 10)])
        tap = 1 if (f // 6) % 2 else 0
        limb(p, [(CX + 11, cy + 4), (CX + 12, cy + 11), (CX + 5, cy + 8 + tap)])
        step = (f % 24) // 6
        p.rectangle((41, 3, 61, 13), fill=WHITE)
        p.rectangle((40, 5, 62, 11), fill=WHITE)
        p.rectangle((42, 15, 44, 17), fill=WHITE)
        for k in range(3):
            y = 7 - (1 if step == k else 0)
            p.rectangle((44 + 6 * k, y, 46 + 6 * k, y + 2), fill="#0a8288" if step >= k else LIMB_SHADE)

    elif state == "sleep":
        br = round(.5 - .5 * math.cos(t))
        cy = CY + 4 + br
        legs(d, cy, ground)
        body(d, cy, TEAL)
        eyes(d, cy, "shut")
        d.rectangle((CX - 1, cy + 4, CX, cy + 4 + (1 - br)), fill=INK)
        limb(p, [(CX - 11, cy + 4), (CX - 14, cy + 9), (CX - 14, cy + 12)])
        limb(p, [(CX + 11, cy + 4), (CX + 14, cy + 9), (CX + 14, cy + 12)])
        # nightcap
        for j in range(8):
            p.line((CX - 7 + j, cy - 11 - j, CX + 7 - j // 3, cy - 11 - j), fill="#5b6cff")
        p.line((CX + 5, cy - 18, CX + 11, cy - 15), fill="#5b6cff", width=2)
        p.rectangle((CX - 9, cy - 11, CX + 8, cy - 9), fill=WHITE)
        p.rectangle((CX + 10, cy - 15, CX + 12, cy - 13), fill=WHITE)
        for k in range(2):
            ph = ((f + 24 * k) % N) / N
            x, y = 48 + round(6 * ph), 18 - round(13 * ph)
            if ph < .5:
                bitmap(p, x, y, "###/.#./###", WHITE)
            elif ph < .92:
                bitmap(p, x, y, "####/..#./.#../####", WHITE)
    else:
        raise ValueError(f"unknown state: {state}")

    rings(im, f, STATES[state][1], CY + (4 if state == "sleep" else 0), state == "sleep")
    im.alpha_composite(outlined(ch))
    im.alpha_composite(top if state == "scan" else outlined(top))
    return im


def save_gif(frames: list[Image.Image], path: Path, transparent: bool) -> None:
    """Saves with one shared palette; index 0 is transparent when asked."""
    cols = sorted({c[1][:3] for fr in frames for c in fr.getcolors(1 << 20) if c[1][3]})
    if len(cols) > 255:
        raise ValueError(f"{len(cols)} colours, a GIF holds 255")
    pal = Image.new("P", (1, 1))
    flat = [1, 2, 3] + [v for c in cols for v in c]
    pal.putpalette(flat + flat[-3:] * (256 - len(flat) // 3))
    out = []
    for fr in frames:
        q = fr.convert("RGB").quantize(palette=pal, dither=Image.Dither.NONE)
        if transparent:
            q.paste(0, (0, 0), fr.getchannel("A").point(lambda a: 0 if a else 255))
        out.append(q)
    extra = {"transparency": 0, "disposal": 2} if transparent else {}
    out[0].save(path, save_all=True, append_images=out[1:], duration=MS, loop=0,
                optimize=False, **extra)


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    out.mkdir(parents=True, exist_ok=True)
    art = {s: [draw(s, f) for f in range(N)] for s in STATES}
    sheet = Image.new("RGBA", (W * N, H * len(STATES)), (0, 0, 0, 0))
    for r, (s, frames) in enumerate(art.items()):
        for f, fr in enumerate(frames):
            sheet.paste(fr, (f * W, r * H))
        save_gif([fr.resize((W * 6, H * 6), Image.Resampling.NEAREST) for fr in frames],
                 out / f"mascot_{s}.gif", True)
    sheet.save(out / "mascot_sprites.png", optimize=True)
    (out / "mascot_sprites.json").write_text(json.dumps({
        "frame": [W, H], "frames": N, "ms_per_frame": MS,
        "rows": {s: i for i, s in enumerate(STATES)}}, indent=2) + "\n")

    z, pad, cap = 5, 16, 34
    tw, th = W * z, H * z
    font = ImageFont.load_default(20)
    over = []
    for f in range(N):
        im = Image.new("RGBA", (3 * tw + 4 * pad, 2 * (th + cap) + 3 * pad), "#02080b")
        d = ImageDraw.Draw(im)
        d.fontmode = "1"
        for i, (s, (label, _)) in enumerate(STATES.items()):
            x, y = pad + i % 3 * (tw + pad), pad + i // 3 * (th + cap + pad)
            d.rectangle((x, y, x + tw - 1, y + th - 1), fill="#0b1f27")
            im.alpha_composite(art[s][f].resize((tw, th), Image.Resampling.NEAREST), (x, y))
            d.text((x + 2, y + th + 7), label, fill=WHITE, font=font)
        over.append(im)
    save_gif(over, out / "mascot_overview.gif", False)


if __name__ == "__main__":
    main()
