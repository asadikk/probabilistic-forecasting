"""Config loading. Paths in config.yaml are relative to the file itself."""

from pathlib import Path

import yaml


DEFAULT_CONFIG: Path = Path(__file__).resolve().parents[2] / "config.yaml"


def load_config(path: str | Path | None = None) -> dict:
    config_path: Path = Path(path or DEFAULT_CONFIG).resolve()
    config: dict = yaml.safe_load(config_path.read_text())

    config["paths"] = {
        key: Path(value) if Path(value).is_absolute() else (config_path.parent / value).resolve()
        for key, value in config["paths"].items()
    }
    config["config_path"] = config_path
    return config


def steps(config: dict) -> tuple[int, int]:
    """Number of history steps and future steps at the configured sample rate."""
    hertz: float = float(config["data"]["hertz"])
    history: float = config["data"]["history_seconds"] * hertz
    future: float = config["data"]["future_seconds"] * hertz

    if abs(history - round(history)) > 1e-9 or abs(future - round(future)) > 1e-9:
        raise ValueError("history_seconds and future_seconds must be whole numbers of samples")

    return int(round(history)), int(round(future))
