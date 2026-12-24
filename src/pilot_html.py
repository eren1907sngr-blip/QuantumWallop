"""Pilot report as one self-contained web page: open it, print it to PDF, or email it.

``report_body`` is the report with its "fraud caught vs. share reviewed" chart (inline SVG, no scripts), shown
in the app; ``report_html`` wraps it as a standalone page. Column names come from uploaded files, so every
piece of text is escaped. Research demo, not financial advice.
"""

from __future__ import annotations

from datetime import date
from html import escape

from .pilot import CURVE_RATES, PilotResult, value_sentence

REPO_URL = "https://github.com/eren1907sngr-blip/QuantumWallop"
_W, _H, _LEFT, _RIGHT, _TOP, _BOTTOM = 640, 340, 64, 22, 14, 60

_DARK = """--surface: #191919; --ink: #efefef; --ink2: #9c9c9c; --grid: #333333;
  --s1: #338ced; --s2: #e76624; --s3: #00a888;"""

#: Report colours and layout, scoped to ``.qwr`` so the app can use them too.
#: ``.dark`` is the class Gradio sets; the page itself follows the system theme.
REPORT_CSS = f"""
.qwr {{--surface: #ffffff; --ink: #191919; --ink2: #666666; --grid: #e4e4e4;
  --s1: #257de0; --s2: #f47230; --s3: #00b894;
  background: var(--surface); color: var(--ink); font-family: system-ui, sans-serif;}}
.dark .qwr {{{_DARK}}}
.qwr figure {{margin: 0; padding: 12px 0;}}
.qwr figcaption {{font-weight: 600; margin-bottom: 8px; color: var(--ink);}}
.qwr svg {{width: 100%; height: auto; display: block;}}
.qwr svg text {{fill: var(--ink2); font-size: 13px;}}
.qwr .legend {{display: flex; flex-wrap: wrap; gap: 4px 18px; font-size: 14px; color: var(--ink); margin-bottom: 8px;}}
.qwr .legend i {{display: inline-block; width: 18px; height: 0; border-top: 3px solid; vertical-align: middle;
  margin-right: 6px;}}
.qwr .legend i.best {{border-top: 2px dashed var(--ink2);}}
.qwr .band {{fill: transparent;}}
.qwr .band:hover {{fill: var(--ink); fill-opacity: 0.07;}}
.qwr h1 {{font-weight: 700; font-size: 1.7rem; line-height: 1.2; margin: 0 0 4px; color: var(--ink);}}
.qwr h2 {{font-weight: 650; font-size: 1.1rem; margin: 28px 0 8px; color: var(--ink);}}
.qwr .sub, .qwr .small {{color: var(--ink2);}}
.qwr .small {{font-size: 0.88rem;}}
.qwr .lead {{font-size: 1.15rem; margin: 20px 0;}}
.qwr .scroll {{overflow-x: auto; contain: inline-size;}}
.qwr table {{border-collapse: collapse; width: 100%; font-size: 0.92rem;}}
.qwr th, .qwr td {{padding: 8px 12px 8px 0; border-bottom: 1px solid var(--grid); text-align: right;
  font-variant-numeric: tabular-nums;}}
.qwr th {{color: var(--ink2); font-weight: 600; vertical-align: bottom;}}
.qwr th:first-child, .qwr td:first-child {{text-align: left;}}
.qwr li {{overflow-wrap: anywhere;}}
.qwr a {{color: inherit; text-decoration: underline;}}
.qwr ul {{list-style: disc; padding-left: 22px;}}
@media (max-width: 640px) {{
  .qwr svg text {{font-size: 22px;}}
  .qwr table {{font-size: 0.8rem;}}
  .qwr th, .qwr td {{padding-right: 5px;}}
}}
"""

_PAGE_CSS = f"""
@media screen and (prefers-color-scheme: dark) {{ .page .qwr {{{_DARK}}} body {{background: #191919;}} }}
body {{margin: 0;}}
main {{max-width: 720px; margin: 0 auto; padding: 32px 20px; line-height: 1.5;}}
button {{font: inherit; padding: 8px 14px; border: 1px solid var(--ink2); border-radius: 8px; background: none;
  color: var(--ink); cursor: pointer;}}
@media print {{ button {{display: none;}} main {{padding: 0;}} figure, table {{break-inside: avoid;}} }}
"""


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
    parts.append(f'<path d="{_path(best)}" fill="none" stroke="var(--ink2)" stroke-width="1.5" stroke-dasharray="6 4"/>')
    for i in reversed(range(len(names))):  # the QNN is first, so it is drawn last, on top
        parts.append(f'<path d="{_path(r.curves[names[i]])}" fill="none" stroke="var(--s{i + 1})" stroke-width="2" '
                     'stroke-linejoin="round" stroke-linecap="round"/>')
    edges = [0.0, *[(a + b) / 2 for a, b in zip(CURVE_RATES, CURVE_RATES[1:], strict=False)], CURVE_RATES[-1]]
    for j, rate in enumerate(CURVE_RATES):  # hover bands: native tooltips need no script
        tip = "\n".join([f"Reviewing the riskiest {rate:.1%}"]
                        + [f"{n}: {r.curves[n][j]:.1%} of fraud caught" for n in names]
                        + [f"Best possible: {best[j]:.1%}"])
        parts.append(f'<rect class="band" x="{_x(edges[j]):.1f}" y="{_TOP}" width="{_x(edges[j + 1]) - _x(edges[j]):.1f}" '
                     f'height="{_H - _TOP - _BOTTOM}"><title>{escape(tip)}</title></rect>')
    parts.append("</svg>")
    legend = "".join(f'<span><i style="border-color: var(--s{i + 1})"></i>{escape(n)}</span>' for i, n in enumerate(names))
    legend += '<span><i class="best"></i>Best possible</span>'
    return (f'<figure><figcaption>Known fraud caught, by how much your team reviews</figcaption>'
            f'<div class="legend">{legend}</div>{"".join(parts)}</figure>')


def headline(r: PilotResult) -> str:
    """The result in one plain sentence, including when a classical model did better."""
    items = list(r.models.items())
    qnn = items[0][1]["1%"]
    name, metrics = max(items[1:], key=lambda kv: kv[1]["1%"]["caught"])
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
    """The report itself, for the app or the page. ``extra`` is trusted HTML placed under the headline."""
    money = r.fraud_value > 0
    value_table = ""
    if money:
        cells = "".join(
            f"<tr><td>{escape(n)}</td><td>{m['1%']['value'] / r.fraud_value:.0%}</td>"
            f"<td>{m['1%']['value_by_loss'] / r.fraud_value:.0%}</td><td>{m['1%']['caught_by_loss']} of {r.fraud_test}</td></tr>"
            for n, m in r.models.items())
        value_table = f"""<h2>Fraud amount caught in the top 1%</h2>
<div class="scroll"><table><thead><tr><th>Model</th><th>Riskiest<br>first</th><th>Highest expected<br>loss first</th>
<th>Cases caught<br>that way</th></tr></thead><tbody>{cells}</tbody></table></div>
<p class="small">Expected loss is the fraud probability times the amount. Reviewing in that order protects more money
when amounts vary a lot, usually at the cost of missing small cases.</p>"""
    rows = "".join(
        f"<tr><td>{escape(name)}</td><td>{m['1%']['caught']} of {r.fraud_test}</td><td>{m['1%']['precision']:.0%}</td>"
        f"<td>{m['5%']['recall']:.1%}</td><td>{m['pr_auc']:.3f}</td></tr>" for name, m in r.models.items())
    facts = [f"Split: {r.split}.",
             f"Trained on {r.n_train:,} transactions, tested on {r.n_test:,} the models had not seen.",
             f"{r.fraud_test:,} of the tested transactions ({r.fraud_test / r.n_test:.2%}) are known fraud.",
             f"{len(r.features)} numeric columns used."]
    if r.dropped_columns:
        more = " ..." if len(r.dropped_columns) > 10 else ""
        facts.append(f"Ignored columns (text or row IDs): {', '.join(r.dropped_columns[:10])}{more}.")
    facts += r.notes
    value = value_sentence(r)
    items = "".join(f"<li>{escape(f)}</li>" for f in facts)
    return f"""<div class="qwr">
<h1>QuantumWallop pilot report</h1>
<div class="sub">{date.today():%B %d, %Y}</div>
<p class="lead">{escape(headline(r))}</p>
{f'<p>{escape(value)}</p>' if value else ""}
{extra}
{chart_html(r)}
<h2>Results by model</h2>
<div class="scroll"><table><thead><tr><th>Model</th><th>Fraud caught<br>(top 1%)</th><th>Alerts that<br>were fraud</th>
<th>Fraud caught<br>(top 5%)</th><th>PR-AUC</th></tr></thead><tbody>{rows}</tbody></table></div>
<p class="small">PR-AUC summarises ranking quality over all thresholds: 1.0 is perfect, random equals the fraud rate.
The dashed line in the chart is the most any model could catch at that review size.</p>
{value_table}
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
