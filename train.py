"""Fit the RGBNT201 paired specific-expert calibration."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
    from fit_calibrated_experts import main
    main()
