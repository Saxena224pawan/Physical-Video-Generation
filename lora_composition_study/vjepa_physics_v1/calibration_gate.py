"""Exit successfully only when the frozen real-video calibration criterion passed."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    passed = bool(report.get("gate", {}).get("passed", False))
    print(json.dumps({"calibration_gate": passed, "criterion": report.get("gate", {}).get("criterion")}))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
