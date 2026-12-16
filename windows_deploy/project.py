"""Shared configuration and atomic JSON output."""
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent

def config(path=ROOT / "config/hardware_config.yaml"):
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)

def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)
