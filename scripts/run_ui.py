"""Start the TrustQA Streamlit frontend (Phase 7) on the loopback interface.

    .venv\\Scripts\\python.exe scripts\\run_ui.py             # http://127.0.0.1:8501

The UI never loads models; it only calls the API at ui.api_base_url (start scripts/run_api.py first).
Streamlit's usage statistics are switched off; uploads are capped at limits.max_upload_mb.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trustqa.config import load_config  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8501)
    args = ap.parse_args(argv)
    cfg = load_config(load_dotenv_file=False)
    cmd = [sys.executable, "-m", "streamlit", "run", str(ROOT / "src" / "trustqa" / "ui" / "app.py"),
           "--server.address", "127.0.0.1", "--server.port", str(args.port),
           "--server.maxUploadSize", str(cfg.limits.max_upload_mb),
           "--browser.gatherUsageStats", "false"]
    return subprocess.call(cmd, cwd=str(ROOT))


if __name__ == "__main__":
    raise SystemExit(main())
