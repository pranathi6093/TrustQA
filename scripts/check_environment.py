"""Print an environment report for PROJECT_STATE.md.

Usage:
    python scripts/check_environment.py            # packages, Tesseract, config
    python scripts/check_environment.py --network  # also test Hugging Face reachability
    python scripts/check_environment.py --json

Exit code 1 if Python is too old, the config is invalid, or Tesseract is missing.
Missing heavy packages are reported but are not an error in Phase 1.
"""

from __future__ import annotations

import argparse
import json
import sys

from trustqa.config import load_config
from trustqa.environment import collect_report
from trustqa.exceptions import ConfigError


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", action="store_true", help="check Hugging Face Hub reachability")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args()

    config_error = None
    tess_cmd = None
    try:
        cfg = load_config()
        tess_cmd = cfg.ocr.tesseract_cmd
    except ConfigError as e:
        config_error = str(e)

    report = collect_report(tesseract_cmd=tess_cmd, check_network=args.network)
    if args.json:
        out = report.as_dict()
        out["config_error"] = config_error
        print(json.dumps(out, indent=2))
    else:
        print(f"Python      : {report.python_version} ({'ok' if report.python_ok else 'TOO OLD, need >=3.11'})")
        print(f"Platform    : {report.platform} [{report.machine}]")
        print(f"Config      : {'ok' if config_error is None else 'INVALID: ' + config_error}")
        t = report.tesseract
        if t.found:
            print(f"Tesseract   : {t.version} at {t.path}; languages: {', '.join(t.languages) or 'none'}")
        else:
            print(f"Tesseract   : MISSING — {t.error}")
        if report.hf_reachable is not None:
            print(f"HF Hub      : {'reachable' if report.hf_reachable else 'UNREACHABLE'}")
        print("Packages:")
        for p in report.packages:
            print(f"  {p.name:<24} {p.version if p.installed else 'NOT INSTALLED'}")
    failed = (not report.python_ok) or config_error is not None or not report.tesseract.found
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
