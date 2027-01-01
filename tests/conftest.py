import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "b23cm1063"
for p in (PKG, PKG / "q1", PKG / "q3"):
    sys.path.insert(0, str(p))
