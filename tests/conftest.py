import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TEST_VIDEO = ROOT / "data" / "raw" / "No 26 1500 mms 35mms.mov"
