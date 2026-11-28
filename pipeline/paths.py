from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("CC_DATA", ROOT / "datasets"))
RESULTS = Path(os.environ.get("CC_RESULTS", ROOT / "results"))
FIGURES = ROOT / "figures"
TABLES = ROOT / "tables"
