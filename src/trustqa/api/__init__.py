"""FastAPI backend (Phase 7).

One backend process owns every model (D-05); the Streamlit UI only calls this API.
Modules: ``app`` (routes, ``create_app``), ``service`` (pipeline ownership, uploads, page
rendering), ``jobs`` (background jobs), ``health``, ``models`` (request/response schemas),
``display`` (display rules shared with the UI; standard library only).

Imports are lazy so ``import trustqa.api.display`` (used by the UI) stays light.
"""

from __future__ import annotations

__all__ = ["create_app", "TrustQAService"]


def __getattr__(name: str):
    if name == "create_app":
        from trustqa.api.app import create_app

        return create_app
    if name == "TrustQAService":
        from trustqa.api.service import TrustQAService

        return TrustQAService
    raise AttributeError(name)
