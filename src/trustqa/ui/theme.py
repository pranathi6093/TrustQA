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
        "bg": "#09090B", "surface-1": "#131418", "surface-2": "#1A1B20", "surface-3": "#24252B",
        "border": "#222329", "border-strong": "#30313A", "text": "#EDEDEF", "text-muted": "#9A9BA3",
        "accent": "#FF7A50", "accent-hover": "#FF9068", "accent-text": "#170A04", "accent-2": "#FFAA5C",
        "ok": "#3DD68C", "warn": "#F5C451", "bad": "#FF5A5F", "neutral": "#9A9BA3",
        "tint": "11%", "shadow": "none", "shadow-pop": "0 20px 50px -20px rgba(0,0,0,.8)",
        "sidebar": "#0E0F12",
    },
    "light": {
        "bg": "#FAF8F5", "surface-1": "#FFFFFF", "surface-2": "#F3F0EB", "surface-3": "#EAE6DF",
        "border": "#E4DFD7", "border-strong": "#CFC8BD", "text": "#1F1D1A", "text-muted": "#6B665F",
        "accent": "#C8442F", "accent-hover": "#B33A27", "accent-text": "#FFFFFF", "accent-2": "#E07A3A",
        "ok": "#177A4E", "warn": "#9A6700", "bad": "#B3263E", "neutral": "#5F6670",
        "tint": "10%", "shadow": "0 1px 2px rgba(31,29,26,.06)", "shadow-pop": "0 2px 8px rgba(31,29,26,.12)",
        "sidebar": "#FFFFFF",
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
