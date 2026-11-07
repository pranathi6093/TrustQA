"""Start the TrustQA FastAPI backend (Phase 7) on the loopback interface.

    .venv\\Scripts\\python.exe scripts\\run_api.py            # api.host / api.port from the config
    .venv\\Scripts\\python.exe scripts\\run_api.py --port 8001

One process, one uvicorn worker: this process owns every model (D-05). The host is always a
loopback address (the config rejects anything else). Interactive API docs: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trustqa.config import LOOPBACK_HOSTS, load_config  # noqa: E402
from trustqa.logging_utils import setup_logging  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=None, help="override api.port")
    args = ap.parse_args(argv)

    cfg = load_config()
    if cfg.api.host not in LOOPBACK_HOSTS:          # also enforced by the config model
        print(f"refusing to bind to {cfg.api.host}: loopback only", file=sys.stderr)
        return 2
    setup_logging(cfg.logging.level, log_dir=cfg.paths.logs_dir if cfg.logging.to_file else None,
                  json_format=cfg.logging.json_format)

    import uvicorn

    from trustqa.api.app import create_app

    app = create_app(config=cfg)
    uvicorn.run(app, host=cfg.api.host, port=args.port or cfg.api.port, workers=1, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
