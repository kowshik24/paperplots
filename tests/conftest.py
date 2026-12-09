import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

SKILL = Path(__file__).resolve().parents[1] / "skills" / "paperplots"
sys.path.insert(0, str(SKILL))
sys.path.insert(0, str(SKILL / "examples"))
sys.path.insert(0, str(SKILL / "scripts"))
