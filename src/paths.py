"""All paths of the project come from here. ONE place to set the data folder:
  1. environment variable PK_DATA (and optionally PK_ROOT), or
  2. config.json next to the src/ folder: {"data_dir": "/path/to/data"}   (the notebook writes it), or
  3. default <root>/data
<root> is the folder that contains src/, cache/, weights/, out/ (the unzipped handoff folder)."""
import json, os
from pathlib import Path

ROOT = Path(os.environ.get("PK_ROOT", Path(__file__).resolve().parent.parent))
_cfg = ROOT / "config.json"
_data = os.environ.get("PK_DATA") or (json.loads(_cfg.read_text()).get("data_dir") if _cfg.exists() else None)
DATA = Path(_data).expanduser() if _data else ROOT / "data"
CACHE, OUT, WEIGHTS = ROOT / "cache", ROOT / "out", ROOT / "weights"
for p in (CACHE, OUT, WEIGHTS):
    p.mkdir(parents=True, exist_ok=True)
