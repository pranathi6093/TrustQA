"""Presentational helpers of the TrustQA UI (no API calls, no session state beyond the theme).

HTML is rendered through ``st.markdown(..., unsafe_allow_html=True)`` so it stays a markdown element
(text the tests read stays readable there); every interpolated value goes through ``html.escape``.
Colours come only from the CSS variables in ``styles.py`` via the tone classes
``tq-ok | tq-warn | tq-bad | tq-neutral``; no literal colour appears here. A status always carries a
text label and a distinct icon (the coral accent and the "bad" red are close in hue), and the raw enum
is always rendered next to the friendly label.
"""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Optional, Sequence

import streamlit as st

from trustqa.ui import views as V
from trustqa.ui.theme import get_theme, toggle_theme

TONE_ICON = {"ok": "check_circle", "warn": "warning", "bad": "cancel", "neutral": "help"}
TONES = tuple(TONE_ICON)


def _tone(tone: str) -> str:
    return tone if tone in TONES else "neutral"


def icon(name: str) -> str:
    """A Material Symbols icon (font bundled with Streamlit) as inline HTML; decorative only."""
    return f'<span class="tq-ico" aria-hidden="true">{escape(name)}</span>'


def block(html_text: str) -> None:
    """Render component HTML as one markdown element (wrapper class ``tq-block``, see styles.py)."""
    st.markdown(f'<div class="tq-block">{html_text}</div>', unsafe_allow_html=True)


_md = block


# --------------------------------------------------------------------------- header and theme
def header(title: str, caption: str, status_html: str = "", link: Optional[tuple[str, str]] = None) -> None:
    """Slim top bar: logo + product name + one-line tagline on the left, the system-health chip and the
    sun/moon theme toggle on the right (normal columns, never fixed-positioned)."""
    with st.container(key="tq_header"):
        left, mid, right = st.columns([1, 0.25, 0.06], vertical_alignment="center")
        with left:
            _md(f'<div class="tq-topbar">{logo(30)}<span class="tq-topbar-name">{escape(title)}</span>'
                f'<span class="tq-topbar-tag">{escape(caption)}</span></div>')
        with mid:
            how = (f'<a class="tq-howlink" href="{escape(link[0])}" target="_blank" rel="noopener">'
                   f'{escape(link[1])}{icon("north_east")}</a>') if link else ""
            _md(f'<div class="tq-hstatus">{how}{status_html}</div>')
        with right:
            theme_toggle()


def section(title: str, text: str = "") -> None:
    """Uniform page-section heading: title and one muted line."""
    _md(f'<div class="tq-section"><div class="tq-section-title">{escape(title)}</div>'
        + (f'<div class="tq-section-text">{escape(text)}</div>' if text else "") + "</div>")


def health_reasons(h: dict) -> list[str]:
    """Plain-language reasons behind a degraded /health (what a visitor sees on hovering the header chip)."""
    out = []
    o = h.get("ollama") or {}
    if not o.get("ok", True):
        out.append("The language model can't be reached, so questions can't be answered yet.")
    missing = [n for n, m in (h.get("models") or {}).items() if not m.get("ok", True)]
    if missing:
        out.append(f"AI model files not downloaded yet ({', '.join(missing)}); they download on first use.")
    idx = h.get("index") or {}
    if not idx.get("ok", True):
        state = (idx.get("detail") or {}).get("state")
        out.append({"empty": "No documents are indexed yet.",
                    "stale": "Some documents changed and need re-indexing.",
                    "busy": "Documents are being indexed right now."}.get(state, "The search index needs attention."))
    if not (h.get("ram") or {}).get("ok", True):
        out.append("Memory is low on this machine; answers may be slow.")
    if not (h.get("tesseract") or {}).get("ok", True):
        out.append("The OCR tool for scanned PDFs is missing.")
    return out


def health_chip(h: Optional[dict]) -> str:
    """Header chip from the already fetched /health result (HTML string; no API call). Hovering it explains
    the state; System status in the sidebar has the full breakdown."""
    if not h:
        return ""
    if "error" in h:
        tip = "The app's backend isn't answering. Reload the page in a minute."
        return f'<span class="tq-tip" data-tip="{escape(tip)}">' + status_chip("error", tone="bad",
                                                                              label="API unavailable") + "</span>"
    ok = h.get("status") == "ok"
    if not ok and warming_up(h):        # normal on a fresh start: not a problem, so no warning colour
        tip = ("Downloading the AI model files after a restart (about a minute, first start only). "
               "Questions already work; the first one may take a little longer.")
        return (f'<span class="tq-tip" data-tip="{escape(tip)}">'
                + status_chip("warming", tone="neutral", label="Warming up") + "</span>")
    reasons = [] if ok else health_reasons(h)
    tip = ("Everything is ready." if ok else " ".join(reasons) or "Some components are not ready yet.")
    tip += " Details: System status in the sidebar."
    return (f'<span class="tq-tip" data-tip="{escape(tip)}">'
            + status_chip("ok" if ok else "degraded", tone="ok" if ok else "warn",
                          label="System healthy" if ok else "Needs attention") + "</span>")


def warming_up(h: dict) -> bool:
    """Degraded only because model weights are not downloaded yet (they download on first use)."""
    others = [h.get(k) or {} for k in ("ollama", "index", "ram", "tesseract")]
    models = (h.get("models") or {}).values()
    return all(c.get("ok", True) for c in others) and any(not m.get("ok", True) for m in models)


def theme_toggle() -> None:
    dark = get_theme() == "dark"
    st.button("", key="tq_theme_toggle", type="tertiary",
              icon=":material/light_mode:" if dark else ":material/dark_mode:",
              help="Switch to the light theme" if dark else "Switch to the dark theme", on_click=toggle_theme)


ASSETS = Path(__file__).resolve().parent / "assets"
LOGO_SVG = (ASSETS / "logo.svg").read_text(encoding="utf-8")


def logo(size: int = 28) -> str:
    """The TrustQA "t" mark as inline SVG (HTML string; decorative). It is drawn in ``currentColor`` and the
    stylesheet sets that to the theme's text colour, so it is near-black on light and white on dark."""
    return (f'<span class="tq-logo" aria-hidden="true">'
            + LOGO_SVG.replace('width="48" height="48"', f'width="{size}" height="{size}"') + "</span>")


def favicon(theme: Optional[str] = None) -> str:
    """Browser-tab icon for the theme: the mark on a light tile (light theme) or a dark tile (dark theme)."""
    return str(ASSETS / f"favicon_{'dark' if (theme or get_theme()) == 'dark' else 'light'}.png")


def brand() -> None:
    _md(f'<div class="tq-brand">{logo(26)}<span>TrustQA</span></div>'
        '<div class="tq-muted tq-brand-sub">Verified answers from your PDFs</div>')


# --------------------------------------------------------------------------- status
def status_chip(status: Optional[str], tone: Optional[str] = None, label: Optional[str] = None) -> str:
    """Pill: icon + friendly label + the raw value in small monospace (HTML string)."""
    t = _tone(tone or V.status_tone(status))
    raw = status or "unknown"
    return (f'<span class="tq-chip tq-{t}">{icon(TONE_ICON[t])}{escape(label or V.status_label(status))}'
            f' <span class="tq-raw">{escape(raw)}</span></span>')


def verdict_banner(status: Optional[str], explanation: str = "") -> None:
    """Tinted banner with a 3px status-coloured left edge: friendly label, raw enum, one sentence."""
    t = _tone(V.status_tone(status))
    _md(f'<div class="tq-banner tq-{t}"><div class="tq-banner-label">{icon(TONE_ICON[t])}'
        f'{escape(V.status_label(status))} <span class="tq-raw">{escape(status or "unknown")}</span></div>'
        + (f'<div class="tq-banner-text">{escape(explanation)}</div>' if explanation else "") + "</div>")


def verdict_line(status: Optional[str], explanation: str = "") -> None:
    """Calm verdict at the top of the answer card: status chip (friendly label + raw enum) and one line."""
    t = _tone(V.status_tone(status))
    _md(f'<div class="tq-verdict tq-{t}">{status_chip(status)}'
        + (f'<span class="tq-verdict-text">{escape(explanation)}</span>' if explanation else "") + "</div>")


def verdict_pill(status: Optional[str], tone: Optional[str] = None, label: Optional[str] = None,
                 meta: str = "", icon_name: Optional[str] = None) -> None:
    """The answer's verdict as one small pill (friendly label; the raw enum stays in the DOM, visually hidden)
    and an optional muted note beside it, such as "1 source"."""
    t = _tone(tone or V.status_tone(status))
    ico = icon(icon_name or {"ok": "check", "warn": "warning", "bad": "cancel", "neutral": "help"}[t])
    _md(f'<div class="tq-verdict tq-{t}"><span class="tq-pill tq-{t}">{ico}{escape(label or V.status_label(status))}'
        f' <span class="tq-raw">{escape(status or "unknown")}</span></span>'
        + (f'<span class="tq-verdict-meta">{escape(meta)}</span>' if meta else "") + "</div>")


def claim_header(status: Optional[str], text: str) -> None:
    """Status chip followed by the claim text (both escaped)."""
    _md(f'{status_chip(status)}&nbsp; <span>{escape(text)}</span>')


# --------------------------------------------------------------------------- jobs
def stage_steps(steps: Sequence[tuple[str, str]], current: Optional[str], queued: bool = False) -> None:
    """Labelled steps with thin connectors: done = ok, current = accent, upcoming = muted.

    ``steps`` are ``(stage_name, label)`` in pipeline order; ``current`` is the job's current stage.
    A queued job shows every step as upcoming; an unknown stage marks nothing as current."""
    names = [s for s, _ in steps]
    pos = -1 if queued or current not in names else names.index(current)
    parts = []
    for i, (_, label) in enumerate(steps):
        state = "done" if i < pos else ("current" if i == pos else "todo")
        mark = icon("check") if state == "done" else str(i + 1)
        if i:
            parts.append('<span class="tq-step-line"></span>')
        parts.append(f'<span class="tq-step {state}"><span class="tq-step-dot">{mark}</span>{escape(label)}</span>')
    _md('<div class="tq-steps">' + "".join(parts) + "</div>")


# --------------------------------------------------------------------------- sidebar health
def health_row(ok: Optional[bool], text: str, tone: Optional[str] = None) -> str:
    """One line: a small dot (ok / warn / neutral when unknown) + the text, kept in ONE span so the
    original wording stays contiguous (HTML string)."""
    t = _tone(tone or ("neutral" if ok is None else ("ok" if ok else "warn")))
    return f'<div class="tq-hrow tq-{t}"><span class="tq-dot"></span><span>{escape(text)}</span></div>'


def group(title: str) -> str:
    return f'<div class="tq-group">{escape(title)}</div>'


# --------------------------------------------------------------------------- empty state and tables
def empty_state(title: str, text: str, steps: Sequence[str]) -> None:
    items = "".join(f"<span><b>{i}</b>{escape(s)}</span>" for i, s in enumerate(steps, 1))
    _md(f'<div class="tq-empty"><div class="tq-empty-title">{escape(title)}</div>'
        f'<div class="tq-empty-text">{escape(text)}</div><div class="tq-empty-steps">{items}</div></div>')


def kv_table(data: Optional[dict], key: str, json_label: str = "Original JSON") -> None:
    """A former JSON block as a two-column field / value table, with the original JSON kept in an
    expander (``st.json(..., expanded=False)``)."""
    rows = V.kv_rows(data)
    if rows:
        st.dataframe(rows, hide_index=True, key=key,
                     column_config={"field": st.column_config.TextColumn("field", width="medium"),
                                    "value": st.column_config.TextColumn("value", width="large")})
    else:
        st.caption("Nothing recorded.")
    with st.expander(json_label):
        st.json(data or {}, expanded=False)
