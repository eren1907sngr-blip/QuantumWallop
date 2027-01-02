"""Pilot report as one self-contained web page: open it, print it to PDF, or email it.

``report_body`` is the report with its "fraud caught vs. share reviewed" chart (inline SVG, no scripts), shown
in the app; ``report_html`` wraps it as a standalone page. Column names come from uploaded files, so every
piece of text is escaped. Research demo, not financial advice.
"""

from __future__ import annotations

from datetime import date
from html import escape

from .pilot import BOOSTING_NAME, COMBINED_NAME, CURVE_RATES, PilotResult, combined_sentence, value_sentence

REPO_URL = "https://github.com/eren1907sngr-blip/QuantumWallop"
_W, _H, _LEFT, _RIGHT, _TOP, _BOTTOM = 640, 340, 64, 22, 14, 60

_DARK = """--surface: #191919; --ink: #efefef; --ink2: #9c9c9c; --grid: #333333;
  --quantum: #02d0d5; --quantum-text: #02d0d5; --other: #7f9798;"""

#: The atom from the logo.
_MARK = ('<svg class="mark" viewBox="0 0 48 48" aria-hidden="true"><g fill="none" stroke="currentColor" stroke-width="2.6">'
         + "".join(f'<ellipse cx="24" cy="24" rx="9" ry="21" transform="rotate({a} 24 24)"/>' for a in (0, 60, 120))
         + '</g><circle cx="24" cy="24" r="4" fill="currentColor"/></svg>')

#: Report colours and layout (teal is only for the quantum model), scoped to ``.qwr`` so the app can use them too.
#: ``.dark`` is the class Gradio sets; the page itself follows the system theme.
REPORT_CSS = f"""
.qwr {{--surface: #ffffff; --ink: #05292b; --ink2: #3d595b; --grid: #dbe2e2;
  --quantum: #008f94; --quantum-text: #00757a; --other: #7f9798;
  background: var(--surface); color: var(--ink); font-family: Figtree, system-ui, sans-serif;}}
.dark .qwr {{{_DARK}}}
.qwr .head {{display: flex; flex-wrap: wrap; justify-content: space-between; align-items: end; gap: 16px 24px;}}
.qwr .brand {{display: flex; align-items: center; gap: 8px; margin-bottom: 24px; font-weight: 600;}}
.qwr .mark {{width: 24px; height: 24px; flex: none;}}
.qwr figure {{margin: 0; padding: 24px 0 0;}}
.qwr figcaption {{font-weight: 600; font-size: 1.15rem; margin-bottom: 8px; color: var(--ink);}}
.qwr figure svg {{width: 100%; height: auto; display: block;}}
.qwr figure svg text {{fill: var(--ink2); font-size: 13px;}}
.qwr .legend {{display: flex; flex-wrap: wrap; gap: 4px 20px; font-size: 14px; color: var(--ink); margin-bottom: 12px;}}
.qwr .legend i {{display: inline-block; width: 20px; height: 0; border-top: 2px solid; vertical-align: middle;
  margin-right: 8px;}}
.qwr .band {{fill: transparent;}}
.qwr .band:hover {{fill: var(--ink); fill-opacity: 0.07;}}
.qwr h1 {{font-weight: 600; font-size: 2rem; line-height: 1.15; margin: 0 0 4px; color: var(--ink);}}
.qwr h2 {{font-weight: 600; font-size: 1.15rem; margin: 40px 0 8px; color: var(--ink);}}
.qwr .sub, .qwr .small {{color: var(--ink2);}}
.qwr .small {{font-size: 0.875rem;}}
.qwr .lead {{font-size: 1.25rem; line-height: 1.45; margin: 24px 0 12px; text-wrap: pretty;}}
.qwr .scroll {{overflow-x: auto; contain: inline-size;}}
.qwr table {{border-collapse: collapse; width: 100%; font-size: 0.9375rem;}}
.qwr th, .qwr td {{padding: 8px 0 8px 16px; border-bottom: 1px solid var(--grid); text-align: right;
  font-variant-numeric: tabular-nums;}}
.qwr th {{color: var(--ink2); font-weight: 400; vertical-align: bottom;}}
.qwr th:first-child, .qwr td:first-child {{text-align: left; padding-left: 0;}}
.qwr .quantum td {{color: var(--quantum-text); font-weight: 600;}}
.qwr li {{overflow-wrap: anywhere;}}
.qwr a {{color: inherit; text-decoration: underline;}}
.qwr ul {{list-style: disc; padding-left: 22px;}}
@media (max-width: 640px) {{
  .qwr figure svg text {{font-size: 22px;}}
  .qwr figure svg .at {{display: none;}}
  .qwr table {{font-size: 0.8rem;}}
  .qwr th, .qwr td {{padding-left: 8px;}}
}}
"""

_PAGE_CSS = f"""
@media screen and (prefers-color-scheme: dark) {{ .page .qwr {{{_DARK}}} body {{background: #191919;}} }}
body {{margin: 0;}}
main {{max-width: 720px; margin: 0 auto; padding: 48px 20px; line-height: 1.5;}}
button {{font: inherit; font-weight: 600; padding: 8px 16px; border: 1px solid var(--ink); border-radius: 8px; background: none;
  color: var(--ink); cursor: pointer;}}
button:focus-visible, a:focus-visible {{outline: 2px solid currentColor; outline-offset: 4px;}}
@media print {{ button {{display: none;}} main {{padding: 0;}} figure, table {{break-inside: avoid;}} }}
"""


def _label(r: PilotResult, name: str) -> str:
    """Short model name for readers; the QNN is always the first model."""
    if name == next(iter(r.models)):
        return "Quantum model"
    return "Combined review list" if name == COMBINED_NAME else name.replace(" (classical)", "")


def _line(r: PilotResult, name: str) -> tuple[str, float, str]:
    """Colour, width and CSS border style of a model's line: teal leads, the rest stay neutral."""
    if name == next(iter(r.models)):
        return "var(--quantum)", 4, "solid"
    if name == COMBINED_NAME:
        return "var(--ink)", 2.5, "dotted"
    return "var(--ink)" if name == BOOSTING_NAME else "var(--other)", 2, "solid"


def _x(rate: float) -> float:
    return _LEFT + rate / CURVE_RATES[-1] * (_W - _LEFT - _RIGHT)


def _y(share: float) -> float:
    return _TOP + (1 - share) * (_H - _TOP - _BOTTOM)


def _path(shares: list[float]) -> str:
    return "M" + " L".join(f"{_x(r):.1f},{_y(s):.1f}" for r, s in zip((0.0, *CURVE_RATES), (0.0, *shares), strict=True))


def chart_html(r: PilotResult) -> str:
    """Share of known fraud caught (y) against share of transactions reviewed (x), one line per model."""
    names = list(r.models)
    best = [min(1.0, max(1, round(rate * r.n_test)) / r.fraud_test) for rate in CURVE_RATES]
    parts = [f'<svg viewBox="0 0 {_W} {_H}" role="img" aria-label="Known fraud caught by share of transactions reviewed">']
    for pct in (0, 25, 50, 75, 100):
        y = _y(pct / 100)
        parts.append(f'<line x1="{_LEFT}" x2="{_W - _RIGHT}" y1="{y:.1f}" y2="{y:.1f}" stroke="var(--grid)"/>'
                     f'<text x="{_LEFT - 8}" y="{y + 5:.1f}" text-anchor="end">{pct}%</text>')
    for rate in (0.01, 0.05, 0.10, 0.15, 0.20):
        parts.append(f'<text x="{_x(rate):.1f}" y="{_H - _BOTTOM + 24}" text-anchor="middle">{rate:.0%}</text>')
    parts.append(f'<text x="{(_LEFT + _W - _RIGHT) / 2}" y="{_H - 6}" text-anchor="middle">'
                 "Share of transactions reviewed, riskiest first</text>")
    parts.append(f'<path d="{_path(best)}" fill="none" stroke="var(--ink2)" stroke-width="1" stroke-dasharray="6 4"/>')
    parts.append(f'<path d="M{_x(0.01):.1f} {_TOP}V{_H - _BOTTOM}" stroke="var(--ink)" stroke-width="1.5"/>'
                 f'<text class="at" x="{_x(0.01) + 8:.1f}" y="{_TOP + 20}">The riskiest 1%</text>')
    for name in reversed(names):  # the QNN is first, so it is drawn last, on top
        color, width, style = _line(r, name)
        dots = ' stroke-dasharray="0.1 6"' if style == "dotted" else ""
        parts.append(f'<path d="{_path(r.curves[name])}" fill="none" stroke="{color}" stroke-width="{width}"{dots} '
                     'stroke-linejoin="round" stroke-linecap="round"/>')
    edges = [0.0, *[(a + b) / 2 for a, b in zip(CURVE_RATES, CURVE_RATES[1:], strict=False)], CURVE_RATES[-1]]
    for j, rate in enumerate(CURVE_RATES):  # hover bands: native tooltips need no script
        tip = "\n".join([f"Reviewing the riskiest {rate:.1%}"]
                        + [f"{_label(r, n)}: {r.curves[n][j]:.1%} of fraud caught" for n in names]
                        + [f"Best possible: {best[j]:.1%}"])
        parts.append(f'<rect class="band" x="{_x(edges[j]):.1f}" y="{_TOP}" width="{_x(edges[j + 1]) - _x(edges[j]):.1f}" '
                     f'height="{_H - _TOP - _BOTTOM}"><title>{escape(tip)}</title></rect>')
    parts.append("</svg>")
    legend = "".join(f'<span><i style="border-top: {width}px {style} {color}"></i>{escape(_label(r, n))}</span>'
                     for n in names for color, width, style in [_line(r, n)])
    legend += '<span><i style="border-top: 1px dashed var(--ink2)"></i>Best possible</span>'
    return (f'<figure><figcaption>Known fraud caught by share reviewed</figcaption>'
            f'<div class="legend">{legend}</div>{"".join(parts)}</figure>')


def headline(r: PilotResult) -> str:
    """The result in one plain sentence, including when a classical model did better."""
    items = list(r.models.items())
    qnn = items[0][1]["1%"]
    classical = [kv for kv in items[1:] if kv[0] != COMBINED_NAME]
    name, metrics = max(classical, key=lambda kv: kv[1]["1%"]["caught"])
    name, other = name.replace(" (classical)", ""), metrics["1%"]
    if qnn["caught"] > other["caught"]:
        versus = f"more than the best classical model ({name}: {other['caught']})"
    elif qnn["caught"] == other["caught"]:
        versus = f"the same as the best classical model ({name})"
    else:
        versus = f"fewer than the best classical model ({name}: {other['caught']})"
    return (f"Reviewing the riskiest 1% ({qnn['alerts']:,} transactions), the quantum model would have caught "
            f"{qnn['caught']} of {r.fraud_test:,} known fraud cases, {versus}.")


def report_body(r: PilotResult, extra: str = "") -> str:
    """The report itself, for the app or the page. ``extra`` is trusted HTML placed beside the title."""
    money = r.fraud_value > 0
    value_head = "<th>Fraud amount<br>in top 1%</th>" if money else ""
    value_cells = {n: f"<td>{m['1%']['value'] / r.fraud_value:.0%}</td>" if money else "" for n, m in r.models.items()}
    rows = "".join(
        f"<tr{' class=quantum' if name == next(iter(r.models)) else ''}><td>{escape(_label(r, name))}</td><td>{m['1%']['caught']} of {r.fraud_test}</td>{value_cells[name]}<td>{m['1%']['precision']:.0%}</td>"
        f"<td>{m['5%']['recall']:.1%}</td><td>{m['pr_auc']:.3f}</td></tr>" for name, m in r.models.items())
    today = date.today()
    facts = [f"{r.split[:1].upper()}{r.split[1:]}.",
             f"Quantum model: {next(iter(r.models))}.",
             f"Trained on {r.n_train:,} transactions, tested on {r.n_test:,} the models had not seen.",
             f"{r.fraud_test:,} of the tested transactions ({r.fraud_test / r.n_test:.2%}) are known fraud.",
             f"{len(r.features)} columns used."]
    if r.dropped_columns:
        more = " ..." if len(r.dropped_columns) > 10 else ""
        facts.append(f"Columns not used (IDs, customer details, or text with no usable link to fraud): {', '.join(r.dropped_columns[:10])}{more}.")
    facts += r.notes
    value = value_sentence(r)
    items = "".join(f"<li>{escape(f)}</li>" for f in facts)
    return f"""<div class="qwr">
<div class="brand">{_MARK}QuantumWallop</div>
<div class="head"><div><h1>Pilot report</h1>
<div class="sub">{today.day} {today:%B %Y}</div></div>{extra}</div>
<p class="lead">{escape(headline(r))}</p>
{f'<p>{escape(value)}</p>' if value else ""}
<p>{escape(combined_sentence(r))}</p>
{chart_html(r)}
<h2>Results by model</h2>
<div class="scroll"><table><thead><tr><th>Model</th><th>Fraud caught<br>in top 1%</th>{value_head}<th>Of those picked,<br>really fraud</th>
<th>Fraud caught<br>in top 5%</th><th style="white-space: nowrap">PR-AUC</th></tr></thead><tbody>{rows}</tbody></table></div>
<p class="small">PR-AUC sums up the whole ranking in one number. 1.0 is perfect, and a random order scores the fraud rate.
The dashed line in the chart is the most any model could catch at that review size.</p>
<h2>How this was tested</h2>
<ul>{items}</ul>
<p class="small">Research demo, not financial advice. The quantum circuit runs on a classical simulator, and results on a
small upload are noisy. <a href="{REPO_URL}">{REPO_URL.removeprefix("https://")}</a></p>
</div>"""


def report_html(r: PilotResult) -> str:
    """The full pilot report as a self-contained page (no external files, prints cleanly)."""
    button = '<button type="button" onclick="window.print()">Print or save as PDF</button>'
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>QuantumWallop pilot report</title><style>{REPORT_CSS}{_PAGE_CSS}</style></head>
<body class="page"><main>{report_body(r, button)}</main></body></html>
"""
