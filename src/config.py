"""Configuration loading: `config.yaml` defaults, overridable by CLI flags."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load the nested YAML config (sections: data, model, train)."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _str2bool(v: str) -> bool:
    return str(v).lower() in {"1", "true", "yes", "y"}


def build_parser(cfg: dict[str, dict[str, Any]], description: str) -> argparse.ArgumentParser:
    """Create an argparse parser exposing every config key as `--key` (flat namespace)."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=str, default=None, help="Path to a config.yaml")
    for section, values in cfg.items():
        group = parser.add_argument_group(section)
        for key, default in values.items():
            arg_type = _str2bool if isinstance(default, bool) else type(default)
            group.add_argument(f"--{key}", type=arg_type, default=None,
                               help=f"{section}.{key} (default: {default})")
    return parser


def merge_cli(cfg: dict[str, dict[str, Any]], args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    """Return a copy of `cfg` with any CLI values that were set applied on top."""
    merged = {s: dict(v) for s, v in cfg.items()}
    for section, values in merged.items():
        for key in values:
            val = getattr(args, key, None)
            if val is not None:
                values[key] = val
    return merged


def parse_config(description: str, argv: list[str] | None = None) -> dict[str, dict[str, Any]]:
    """Load config.yaml (or `--config`) and apply CLI overrides."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=None)
    known, _ = pre.parse_known_args(argv)
    cfg = load_config(known.config)
    args = build_parser(cfg, description).parse_args(argv)
    return merge_cli(cfg, args)
