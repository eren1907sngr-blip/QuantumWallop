"""The app's own HTML: nothing loaded from elsewhere, live leaderboard numbers, escaped text."""

from __future__ import annotations

from src import app_pages as ui


def _leaderboard(model: str = "Gradient boosting (classical)") -> dict:
    row = {"rank": 1, "model": model, "quantum": False, "caught_1pct": 1400, "recall_1pct": 0.5,
           "precision_1pct": 1.0, "recall_5pct": 0.67, "pr_auc": 0.7531}
    quantum = {**row, "rank": 2, "model": "QuantumWallop QNN (4 qubits, quantum)", "quantum": True}
    return {"updated_at": "2027-01-01T23:18:39Z", "errors": {"creditcard": "timeout"}, "datasets": {"elliptic": {
        "description": "Bitcoin transactions (Elliptic, 46,564 labelled)", "n_test": 13969, "fraud_test": 879,
        "alerts_1pct": 140, "max_caught_1pct": 140, "rows": [row, quantum]}}}


def test_style_sheet_is_self_contained() -> None:
    css = ui.app_css()
    assert "data:font/woff2" in css and "data:image/png" in css
    assert "url(http" not in css and ".png)" not in css and ".woff2)" not in css
    assert "</style" not in css and "</script" not in ui.app_head()[:-len("</script>")].split("<script>")[1]


def test_boards_show_the_published_numbers() -> None:
    page = ui.boards(_leaderboard())
    for text in ("46,564", "13,969", "879", "1,400 (50.0%)", "0.753", "<td>Gradient boosting</td>", "QNN (4 qubits)<"):
        assert text in page
    assert page.count("class=quantum") == 1
    assert "not updated in the last run" in page  # the dataset that failed
    assert "not financial advice" in page
    assert ui.updated_line(_leaderboard()) == "Updated 1 January 2027 · 23:18 UTC"


def test_boards_without_results_and_with_odd_names() -> None:
    assert ui.boards(None).count("No results.") == len(ui.BOARDS)
    assert "not available" in ui.updated_line(None)
    assert "<script>" not in ui.boards(_leaderboard("<script>"))


def test_api_page_copies_a_working_request() -> None:
    page = ui.api_page({"model": "card", "transactions": [[1.5, 2.5]]})
    assert "[[1.5, 2.5]]" in page and "$URL/mcp" in page and "not financial advice" in page


def test_mcp_page_copies_this_servers_address() -> None:
    page = ui.mcp_page()
    assert 'data-copy="$URL/mcp"' in page and "claude mcp add --transport http quantumwallop $URL/mcp" in page
    assert page.count("<span data-address>") == 2 and "not financial advice" in page


def test_mascot_page_has_its_three_moods() -> None:
    page = ui.mascot_page()
    for text in ("Meet the mascot", "Ready", "Thinking", "On alert", "pose big ready"):
        assert text in page


def test_every_page_is_in_the_menu() -> None:
    script = (ui.ASSETS / "app" / "app.js").read_text()
    for key, label, _ in ui.PAGES:
        assert f'href="#{key}"' in ui.menu() and label in ui.menu() and f'"{key}"' in script
        assert f"html[data-page={key}] #page-{key}" in ui.app_css()
