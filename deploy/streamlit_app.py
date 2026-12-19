"""TrustQA hosted demo: entry point for Streamlit Community Cloud.

Deploy settings: repository this one, branch main, main file path ``deploy/streamlit_app.py``, Python 3.12.
Secrets (app settings > Secrets):  GROQ_API_KEY = "gsk_..."

One process runs both halves: the FastAPI backend starts once in a background thread on 127.0.0.1 and the
regular TrustQA Streamlit UI talks to it over HTTP, exactly like the two-process local setup. On the first
start the five evaluated papers are downloaded from arXiv and indexed (a few minutes), see trustqa.cloud.
"""

from __future__ import annotations

import os
import secrets
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("TRUSTQA_CONFIG", str(ROOT / "configs" / "cloud.yaml"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import streamlit as st  # noqa: E402


def _secret(name: str) -> None:
    """Copy a Streamlit secret into the environment, where the config reads it (never logged or shown)."""
    if os.environ.get(name):
        return
    try:
        value = st.secrets.get(name)
    except Exception:  # noqa: BLE001 - no secrets file at all
        value = None
    if value:
        os.environ[name] = str(value)


_secret("GROQ_API_KEY")
_secret("HF_TOKEN")

from trustqa.config import load_config  # noqa: E402
from trustqa.logging_utils import setup_logging  # noqa: E402


def _fresh_modules(package: str, files: list[Path]) -> None:
    """Streamlit Cloud pulls new commits into a running process and re-runs only this script, so a module can
    still be the old version in sys.modules (missing names -> ImportError / TypeError). Drop ``package`` and its
    submodules when their files changed so the new code loads. (The API already running in its thread keeps its
    code until the app is rebooted.)"""
    import importlib

    stamp = max((p.stat().st_mtime for p in files if p.is_file()), default=0.0)
    if getattr(sys.modules.get(package), "_tq_stamp", None) == stamp:
        return
    for name in [m for m in sys.modules if m == package or m.startswith(package + ".")]:
        del sys.modules[name]
    importlib.import_module(package)._tq_stamp = stamp


SRC = ROOT / "src" / "trustqa"
_fresh_modules("trustqa.cloud", [SRC / "cloud.py"])
_fresh_modules("trustqa.ui", list((SRC / "ui").rglob("*")))
from trustqa.cloud import BootstrapState, bootstrap_demo_corpus, restore_demo_library, start_backend  # noqa: E402
from trustqa.ui.app import main  # noqa: E402
from trustqa.ui.client import TrustQAClient  # noqa: E402


@st.cache_resource(show_spinner="Starting TrustQA…")
def _backend() -> tuple[str, BootstrapState]:
    """Once per server process: start the API, then load the demo library in the background."""
    # first boot: unpack the pre-built demo library (no indexing on this CPU), and use the exact embedder
    # revision it was indexed with so the index is never considered stale
    library = restore_demo_library(ROOT / "deploy" / "demo_library.tar.gz", ROOT / "data")
    if library and library.get("embedding_revision"):
        os.environ.setdefault("TRUSTQA__MODELS__EMBEDDING__REVISION", library["embedding_revision"])
    cfg = load_config(load_dotenv_file=False)
    setup_logging(cfg.logging.level, log_dir=None, json_format=cfg.logging.json_format)
    base = start_backend(cfg)
    state = BootstrapState()
    client = TrustQAClient(base, timeout_s=300.0)
    threading.Thread(target=bootstrap_demo_corpus, args=(client, state, cfg), name="trustqa-demo-bootstrap",
                     daemon=True).start()
    return base, state



def _notice(state: BootstrapState) -> bool:
    def render() -> None:
        if not os.environ.get("GROQ_API_KEY"):
            st.warning("This deployment has no GROQ_API_KEY secret, so questions cannot be answered yet.",
                       icon=":material/key:")
        if state.stage == "failed":
            st.warning(state.message, icon=":material/warning:")
        elif state.stage != "ready":
            st.info(f"{state.message} The page refreshes by itself.", icon=":material/hourglass_top:")

    if state.done:
        render()
        return False
    else:
        @st.fragment(run_every=5)
        def live() -> None:
            render()
            if state.done:
                st.session_state.pop("tq_health", None)   # re-check health now that the library and models are ready
                st.rerun()

        live()
        return True


base_url, boot = _backend()
# one random token per browser session: the backend shows and searches this visitor's uploads for them only
visitor = st.session_state.setdefault("tq_visitor", secrets.token_urlsafe(24))
main(TrustQAClient(base_url, timeout_s=60.0, owner=visitor), notice=lambda: _notice(boot),
     upload_note="Your PDFs are private: only you can see and search them in this browser session, and they "
                 "are deleted after 6 hours without use.")
