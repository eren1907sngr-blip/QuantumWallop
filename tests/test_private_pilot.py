"""Checks that the private pilot setup stays private (no open port, no public Funnel)."""

import json
from pathlib import Path

import yaml

PILOT = Path(__file__).parent.parent / "examples" / "private-pilot"


def test_private_pilot_is_only_reachable_over_the_tailnet() -> None:
    services = yaml.safe_load((PILOT / "compose.yaml").read_text())["services"]
    assert not any("ports" in service for service in services.values())
    assert services["quantumwallop"]["network_mode"] == "service:tailscale"

    serve = json.loads((PILOT / "serve" / "serve.json").read_text())
    assert not any(serve["AllowFunnel"].values())
    (site,) = serve["Web"].values()
    assert site["Handlers"]["/"]["Proxy"] == "http://127.0.0.1:7860"
