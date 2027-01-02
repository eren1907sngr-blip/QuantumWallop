"""Look of the web app: menu, page headers, leaderboard, API and MCP page as HTML, plus the style sheet.

``app.py`` builds the working parts with Gradio and places them between these pieces. Everything in
``assets/app`` is put into the page itself, so the app also looks right behind ``QW_SHARE`` or offline.
"""

from __future__ import annotations

import base64
import json
import re
from datetime import datetime
from functools import lru_cache
from html import escape
from pathlib import Path
from typing import Any

from .leaderboard import DISCLAIMER

ASSETS = Path(__file__).resolve().parents[1] / "assets"
REPO_URL = "https://github.com/eren1907sngr-blip/QuantumWallop"

_GITHUB = ("M12 .297c-6.63 0-12 5.373-12 12 0 5.303 3.438 9.8 8.205 11.385.6.113.82-.258.82-.577 0-.285-.01-1.04-.015-2.04"
           "-3.338.724-4.042-1.61-4.042-1.61C4.422 18.07 3.633 17.7 3.633 17.7c-1.087-.744.084-.729.084-.729 1.205.084 "
           "1.838 1.236 1.838 1.236 1.07 1.835 2.809 1.305 3.495.998.108-.776.417-1.305.76-1.605-2.665-.3-5.466-1.332"
           "-5.466-5.93 0-1.31.465-2.38 1.235-3.22-.135-.303-.54-1.523.105-3.176 0 0 1.005-.322 3.3 1.23.96-.267 1.98"
           "-.399 3-.405 1.02.006 2.04.138 3 .405 2.28-1.552 3.285-1.23 3.285-1.23.645 1.653.24 2.873.12 3.176.765.84 "
           "1.23 1.91 1.23 3.22 0 4.61-2.805 5.625-5.475 5.92.42.36.81 1.096.81 2.22 0 1.606-.015 2.896-.015 3.286 0 "
           ".315.21.69.825.57C20.565 22.092 24 17.592 24 12.297c0-6.627-5.373-12-12-12")

#: Line icons (Lucide, ISC licence), drawn on a 24 x 24 grid.
_ICONS = {
    "chat": '<path d="M21 15a2 2 0 0 1-2 2H8l-4 4V5a2 2 0 0 1 2-2h13a2 2 0 0 1 2 2z"/>',
    "file": '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7zM14 2v6h6M8 13h8M8 17h8M8 9h2"/>',
    "flask": '<path d="M9 2v7.5L3.6 19a2 2 0 0 0 1.7 3h13.4a2 2 0 0 0 1.7-3L15 9.5V2M8 2h8M6.5 15.5h11"/>',
    "trophy": '<path d="M7 3h10v7a5 5 0 0 1-10 0zM7 5H3v2a4 4 0 0 0 4 4M17 5h4v2a4 4 0 0 1-4 4M12 15v4M7 21h10M9 21c0-1.5 1-2 3-2s3 .5 3 2"/>',
    "code": '<path d="m7 7-5 5 5 5M17 7l5 5-5 5M14 4l-4 16"/>',
    "feedback": '<path d="M12 21a9 9 0 1 0-8-4.9L3 21l4.9-1A9 9 0 0 0 12 21zM12 8v4M12 16h.01"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-5M12 8h.01"/>',
    "open": '<path d="M15 3h6v6M10 14 21 3M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/>',
    "copy": '<rect x="8" y="8" width="14" height="14" rx="2"/><path d="M4 16a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2"/>',
    "layers": '<path d="m12 2 10 5-10 5L2 7zM2 12l10 5 10-5M2 17l10 5 10-5"/>',
    "atom": '<circle cx="12" cy="12" r="6.8"/><path d="M5.8 8.2C1.4 5.4 0 9 4.6 12 0 15 1.4 18.6 5.8 15.8M18.2 8.2c4.4-2.8 5.8.8 1.2 3.8 4.6 3 3.2 6.6'
            '-1.2 3.8M9.7 10.6v.6M14.3 10.6v.6M9.4 14.2q2.6 2 5.2 0"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.7 4 3 9 3s9-1.3 9-3V5M3 12c0 1.7 4 3 9 3s9-1.3 9-3"/>',
}

#: Menu entries: address after ``#``, label, icon.
PAGES = (("chat", "Chat", "chat"), ("score", "Score CSV", "file"), ("pilot", "Pilot", "flask"),
         ("leaderboard", "Leaderboard", "trophy"), ("api", "API", "code"), ("mcp", "MCP", "layers"), ("mascot", "Mascot", "atom"))

#: Leaderboard tabs: dataset name, tab label, heading.
BOARDS = (("elliptic", "Bitcoin", "Bitcoin transactions · Elliptic"),
          ("creditcard", "Card payments", "Card payments · European cardholders"),
          ("synthetic", "Synthetic sample", "Synthetic sample"))


def icon(name: str) -> str:
    """One line icon as inline SVG."""
    return f'<svg class="i" viewBox="0 0 24 24" aria-hidden="true">{_ICONS[name]}</svg>'


def _data_uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


@lru_cache(maxsize=1)
def app_css() -> str:
    """The style sheet with its font and pictures inside."""
    css = (ASSETS / "app" / "app.css").read_text(encoding="utf-8")
    css = css.replace("url(figtree.woff2)", f"url({_data_uri(ASSETS / 'api-docs' / 'figtree.woff2', 'font/woff2')})")
    return re.sub(r"url\((\w+\.png)\)", lambda m: f"url({_data_uri(ASSETS / 'app' / m[1], 'image/png')})", css)


@lru_cache(maxsize=1)
def app_head() -> str:
    """Style sheet and script. Not Gradio's ``css=``: it rewrites selectors, but not the ones inside ``@media``."""
    return f"<style>{app_css()}</style><script>{(ASSETS / 'app' / 'app.js').read_text(encoding='utf-8')}</script>"


def menu() -> str:
    """The dark menu: a column on the left, a bar at the bottom on phones."""
    links = "".join(f'<a href="#{key}" data-page="{key}">{icon(ic)}<span>{label}</span></a>' for key, label, ic in PAGES)
    rings = "".join(f'<ellipse cx="24" cy="24" rx="8.5" ry="21" transform="rotate({a} 24 24)"/>' for a in (0, 60, 120))
    return (f'<a class="brand" href="#chat"><svg viewBox="0 0 48 48" aria-hidden="true"><g>{rings}</g>'
            '<circle cx="24" cy="24" r="3.4"/></svg><b>Quantum<span>Wallop</span></b></a>'
            f'<nav aria-label="Pages">{links}</nav>'
            '<svg class="waves" viewBox="0 0 306 130" preserveAspectRatio="none" aria-hidden="true">'
            '<path class="band" d="M0 44C60 18 110 40 160 66S250 100 306 102V50C250 60 210 90 160 66S60 18 0 44z"/>'
            '<path d="M0 44C60 18 110 40 160 66S250 100 306 102M0 82C50 40 100 62 160 66S250 62 306 50'
            'M0 122C70 100 110 78 160 66S240 2 306 0"/></svg><i class="pixels" aria-hidden="true"></i>'
            f'<div class="links"><a href="{REPO_URL}"><svg class="i solid" viewBox="0 0 24 24" aria-hidden="true">'
            f'<path d="{_GITHUB}"/></svg><span>GitHub</span></a>'
            '<a href="https://atmaca.company"><i class="hawk" aria-hidden="true"></i><span>Atmaca</span></a>'
            f'<a href="{REPO_URL}/issues">{icon("feedback")}<span>Feedback</span></a></div>')


def title(text: str, sub: str, extra: str = "") -> str:
    """Heading and first sentence of a page."""
    return f'<header class="title"><div><h1>{escape(text)}</h1><p>{escape(sub)}</p></div>{extra}</header>'


def section(text: str, sub: str = "") -> str:
    """Heading of a part of a page."""
    return f"<h2>{escape(text)}</h2>" + (f"<p>{escape(sub)}</p>" if sub else "")


def footer(extra: str = "") -> str:
    """Last line of every page; phones also get the links that the menu has no room for."""
    return (f'<p class="foot">{DISCLAIMER}{extra}<br><a href="{REPO_URL}">GitHub</a><a href="https://atmaca.company">Atmaca</a>'
            f'<a href="{REPO_URL}/issues">Feedback</a></p>')


def hello() -> str:
    """The greeting shown while a room has no messages."""
    return ('<div class="hello"><i class="mascot" role="img" aria-label="The QuantumWallop mascot waving"></i>'
            "<div><h2>Hi, I’m QuantumWallop.</h2><p>Score a transaction or explore the quantum circuit.</p></div></div>"
            "<h3>Things you can try</h3>")


def numbers_note(n_raw: int, n_inputs: int) -> str:
    """Which lists of numbers the chat accepts."""
    what = (f"raw columns or the {n_inputs} already-reduced features" if n_raw != n_inputs
            else f"the model’s {n_inputs} columns in order")
    return f'<div class="note">{icon("info")}<span>You can also enter numeric features ({what}).</span></div>'


# ---------------------------------------------------------------- leaderboard
def board_tabs() -> str:
    """One radio button per dataset; the style sheet shows the chosen one's results."""
    return '<div class="tabs" role="radiogroup" aria-label="Dataset">' + "".join(
        f'<label><input type="radio" name="board" value="{key}"{" checked" if i == 0 else ""}><span>{label}</span></label>'
        for i, (key, label, _) in enumerate(BOARDS)) + "</div>"


def updated_line(lb: dict[str, Any] | None) -> str:
    """When the published results were made."""
    if not lb or not lb.get("updated_at"):
        return "Results are not available right now."
    t = datetime.strptime(lb["updated_at"], "%Y-%m-%dT%H:%M:%SZ")
    return f"Updated {t.day} {t:%B %Y} · {t:%H:%M} UTC"


def _short(model: str) -> str:
    """Model name without the note on whether it is classical or quantum (bold says that)."""
    return model.replace(" (classical)", "").replace(", quantum)", ")")


def _board(key: str, heading: str, d: dict[str, Any]) -> str:
    total = re.search(r"\d[\d,]{3,}", d["description"])  # the number of rows is only in the description
    stats = ([(total[0], "transactions" if key == "creditcard" else "rows" if key == "synthetic" else "labeled")] if total else [])
    stats += [(f"{d['n_test']:,}", "test transactions"), (f"{d['fraud_test']:,}", "known fraud")]
    paid = all("amount_1pct" in r for r in d["rows"])  # only datasets with transaction amounts
    head = ["Rank", "Model", "Fraud caught (top 1%)", *(["Amount caught (top 1%)"] if paid else []),
            "Alerts that were fraud", "Caught in top 5%", "PR-AUC"]
    rows = ""
    for r in d["rows"]:
        cells = [r["rank"], escape(_short(r["model"])), f"{r['caught_1pct']:,} ({r['recall_1pct']:.1%})",
                 *([f"{r['amount_1pct']:.1%}"] if paid else []),
                 f"{r['precision_1pct']:.0%}", f"{r['recall_5pct']:.1%}", f"{r['pr_auc']:.3f}"]
        rows += f'<tr{" class=quantum" if r["quantum"] else ""}>' + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"
    most = ("" if d["max_caught_1pct"] == d["alerts_1pct"]
            else f" The most any model can catch there is {d['max_caught_1pct']:,}.")
    return (f'<section class="board" data-board="{key}"><h2>{escape(heading)}</h2><div class="stats">'
            + "".join(f"<div><b>{n}</b><span>{escape(what)}</span></div>" for n, what in stats)
            + f"</div><p>Top 1% = {d['alerts_1pct']:,} alerts.{most} Ranked by fraud caught in the top 1%, then PR-AUC.</p>"
            '<div class="scroll" tabindex="0" role="region" aria-label="Results"><table><thead><tr>'
            + "".join(f'<th scope="col">{h}</th>' for h in head) + f"</tr></thead><tbody>{rows}</tbody></table></div></section>")


def boards(lb: dict[str, Any] | None) -> str:
    """Every dataset's numbers and ranking."""
    found = (lb or {}).get("datasets") or {}
    errors = (lb or {}).get("errors") or {}
    out = ""
    for key, _, heading in BOARDS:
        if key in found:
            out += _board(key, heading, found[key])
        else:
            why = "This dataset was not updated in the last run." if key in errors else "Press Refresh to try again in a minute."
            out += f'<section class="board" data-board="{key}"><h2>{escape(heading)}</h2><p>No results. {why}</p></section>'
    return out + footer(" Models with a quantum part in bold.")


# ---------------------------------------------------------------- API page
def _code(shown: str, copied: str, label: str = "") -> str:
    """A dark code box; the button copies ``copied`` with ``$URL`` replaced by this server's address."""
    return (f'<div class="code">{label}<pre tabindex="0">{shown}</pre>'
            f'<button type="button" data-copy="{escape(copied)}" aria-label="Copy the command">{icon("copy")}</button></div>')


def api_page(example: dict[str, Any] | None = None) -> str:
    """The developer page. ``example`` is a request that works, used for the copied command."""
    body = json.dumps(example or {"model": "card", "transactions": [[0.0, -1.36]]})
    curl = ('<i>curl</i> -X POST <i>$URL</i>/api/score <i>-H</i> <u>\'Content-Type: application/json\'</u> \\\n'
            '  <i>-d</i> <u>\'{"model": "card", "transactions": [[0.0, -1.36, ...]]}\'</u>')
    copied = f"curl -X POST $URL/api/score -H 'Content-Type: application/json' \\\n  -d '{body}'"
    connect = "claude mcp add --transport http quantumwallop $URL/mcp"
    return (title("Developer API", "Score transactions from your own systems over HTTP.",
                  f'<a class="docs" href="/docs/" target="_blank">{icon("open")}<b>Interactive API docs</b><span>/docs</span></a>')
            + '<h2>Score transactions</h2><div class="card"><p class="route"><b>POST</b><code>/api/score</code>'
            "<span>Score a batch of transactions for a model.</span></p>"
            + _code(curl, copied, "<p><b>Example</b> (curl):</p>")
            + "<p>Each result has: <code>fraud_probability</code>, <code>risk</code> (high / elevated / low) and "
            "<code>drivers</code>.</p></div>"
            f'<div class="pair"><div class="card side">{icon("layers")}<div><p class="route"><b>GET</b><code>/api/models</code></p>'
            "<p>Lists the models and their input columns.</p></div></div>"
            f'<div class="card side">{icon("database")}<div><p class="route"><b>POST</b><code>/api/rank</code></p>'
            "<p>Train on labeled history and rank new transactions.</p></div></div></div>"
            '<h2>Connect AI assistants (MCP)</h2><div class="card side"><i class="terminal" aria-hidden="true"></i><div>'
            "<p>Add <code>$URL/mcp</code> as a custom connector.</p>" + _code(connect, connect) + "</div></div>" + footer())


# ---------------------------------------------------------------- MCP page
def mascot_page() -> str:
    """Who the mascot is: one big picture and its three moods."""
    moods = (("ready", "Ready", "Always curious."), ("thinking", "Thinking", "Taking a closer look."),
             ("alert", "On alert", "Something needs attention."))
    rays = '<svg viewBox="0 0 10 17" aria-hidden="true"><path d="M5 0v1h1v1h1v1h1v1h2v2H8V5H7V4H6V3H5V2H4V0zM0 8h8v2H0zM5 17v-1h1v-1h1v-1h1v-1h2v-2H8v1H7v1H6v1H5v1H4v2z"/></svg>'
    return (f'<div class="meet"><h1>{rays}<span>Meet the mascot</span>{rays}</h1>'
            '<i class="pose big ready" role="img" aria-label="The mascot, a small teal atom, cheering"></i>'
            "<h2>A little atom with a big personality.</h2><ul>"
            + "".join(f'<li><i class="pose {key}" aria-hidden="true"></i><h3>{name}</h3><p>{what}</p></li>' for key, name, what in moods)
            + "</ul></div>")


def mcp_page() -> str:
    """How to use the MCP server (``src/mcp_server.py``) from an AI assistant."""
    url = '<span data-address>https://app.quantumwallop.atmaca.company</span>/mcp'  # app.js puts this server's address in
    connect = "claude mcp add --transport http quantumwallop $URL/mcp"
    tools = (("Score transactions", "Get model scores for a batch of transactions."),
             ("Rank transactions", "Train on labeled history and rank new transactions."),
             ("Run a pilot", "Try a small, labeled experiment to evaluate performance."))
    return (title("Connect your AI assistant", "Use QuantumWallop through the Model Context Protocol.",
                  '<i class="connect" role="img" aria-label="The mascot connecting two computers"></i>')
            + f'<div class="card server"><h2>MCP server</h2><div><pre tabindex="0">{url}</pre>'
            f'<button type="button" data-copy="$URL/mcp">{icon("copy")}<span>Copy</span></button></div></div>'
            f'<div class="pair"><div class="card side">{icon("layers")}<div><h3>Custom connector</h3>'
            "<p>Add the server URL to your MCP-compatible client.</p></div></div>"
            '<div class="card claude"><div><i class="terminal" aria-hidden="true"></i><h3>Claude Code</h3></div>'
            + _code(f"claude mcp add --transport http quantumwallop {url}", connect) + '</div></div><div class="tools">'
            + "".join(f'<div class="card"><i aria-hidden="true"></i><div><h3>{name}</h3><p>{what}</p></div></div>'
                      for name, what in tools) + "</div>" + footer())
