"""Design tokens of the TrustQA UI and the session's theme choice (no other Streamlit state).

Two themes are authored separately (not a mechanical inversion): ``dark`` (default; also the native
Streamlit theme in ``.streamlit/config.toml``) and a warm ``light`` theme that ``styles.py`` lays over
the native dark widgets. Every colour used by the UI comes from these tokens.

Status tones carry meaning only: ``ok`` verified / supported / healthy / valid, ``warn`` partially
supported / degraded / stale, ``bad`` contradicted / invalid / failed, ``neutral`` insufficient evidence /
unknown / not indexed. The coral ``accent`` is for interactive elements only, never for a status.
"""

from __future__ import annotations

import streamlit as st

THEME_KEY = "tq_theme"                 # session key: "dark" | "light"
DEFAULT = "dark"
THEMES = ("dark", "light")

TOKENS: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#0E0F11", "surface-1": "#16181B", "surface-2": "#1D2024", "surface-3": "#252930",
        "border": "#2A2E33", "border-strong": "#3A3F46", "text": "#ECEDEE", "text-muted": "#9BA1A8",
        "accent": "#E8624F", "accent-hover": "#F07A68", "accent-text": "#141414",
        "ok": "#3FB27F", "warn": "#E0A33A", "bad": "#F2555D", "neutral": "#8B929A",
        "tint": "14%", "shadow": "none", "shadow-pop": "0 4px 16px rgba(0,0,0,.45)",
    },
    "light": {
        "bg": "#FAF8F5", "surface-1": "#FFFFFF", "surface-2": "#F3F0EB", "surface-3": "#EAE6DF",
        "border": "#E4DFD7", "border-strong": "#CFC8BD", "text": "#1F1D1A", "text-muted": "#6B665F",
        "accent": "#C8442F", "accent-hover": "#B33A27", "accent-text": "#FFFFFF",
        "ok": "#177A4E", "warn": "#9A6700", "bad": "#B3263E", "neutral": "#5F6670",
        "tint": "10%", "shadow": "0 1px 2px rgba(31,29,26,.06)", "shadow-pop": "0 2px 8px rgba(31,29,26,.12)",
    },
}


def get_theme() -> str:
    """The session's theme; anything unexpected falls back to the default (never fails)."""
    value = st.session_state.get(THEME_KEY, DEFAULT)
    return value if value in THEMES else DEFAULT


def init_theme() -> str:
    st.session_state.setdefault(THEME_KEY, DEFAULT)
    return get_theme()


def toggle_theme() -> None:
    """``on_click`` callback of the header toggle; touches no other session or widget state."""
    st.session_state[THEME_KEY] = "light" if get_theme() == "dark" else "dark"
