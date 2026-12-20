"""The TrustQA UI stylesheet: one ``<style>`` block per run, injected with ``st.html``.

The block is ``:root{--tq-*}`` for the active theme (tokens from ``theme.py``), then static rules that
use ``var(--tq-*)`` only (no literal colour in any rule). For the light theme a second layer re-colours
the native dark Streamlit widgets (selectors verified against streamlit 1.66.1 in a real browser,
Spike S1 2026-11-29). Selectors are kept to ``data-testid`` attributes, ``st-key-<key>`` classes of
keyed containers and the react-aria roles; if one stops matching after an upgrade the widget falls
back to the native dark style, the app stays usable.

Canvas-drawn ``st.dataframe`` cannot be re-coloured by CSS: in light mode it is approximated with an
invert filter on the dataframe element ONLY (never on images or the page preview).
"""

from __future__ import annotations

import streamlit as st

from trustqa.ui.theme import TOKENS, get_theme

# --------------------------------------------------------------------------- both themes
BASE_CSS = """
.stApp { font-family: Inter, "Segoe UI", system-ui, -apple-system, sans-serif; }
.tq-mono, .tq-raw { font-family: "JetBrains Mono", "Cascadia Code", Consolas, monospace; }

/* header row: title and theme toggle on one centred line */
.st-key-tq_header [data-testid="stHorizontalBlock"] { align-items: center !important; }
.st-key-tq_header [data-testid="stHeading"], .st-key-tq_header [data-testid="stHeadingWithActionElements"],
.st-key-tq_header [data-testid="stHeading"] [data-testid="stMarkdownContainer"] { margin: 0 !important; padding: 0 !important; }
.st-key-tq_header [data-testid="stHeading"] h1 { padding: 0 !important; margin: 0 !important; font-size: 1.625rem;
  line-height: 1.2; letter-spacing: -0.01em; }
.st-key-tq_theme_toggle { display: flex; justify-content: flex-end; }
.st-key-tq_theme_toggle button { min-height: 2.25rem; }

/* buttons: accent fill with accent-text label; focus ring on buttons only */
[data-testid="stBaseButton-primary"] { background-color: var(--tq-accent) !important; border-color: var(--tq-accent) !important;
  color: var(--tq-accent-text) !important; }
[data-testid="stBaseButton-primary"]:hover:not(:disabled) { background-color: var(--tq-accent-hover) !important;
  border-color: var(--tq-accent-hover) !important; }
[data-testid^="stBaseButton"] [data-testid="stMarkdownContainer"],
[data-testid^="stBaseButton"] [data-testid="stMarkdownContainer"] p { color: inherit !important; }
[data-testid^="stBaseButton"]:focus-visible { outline: 2px solid var(--tq-accent) !important; outline-offset: 2px; }
button:disabled { opacity: .5; cursor: not-allowed; }
[data-testid^="stBaseButton"], [data-testid="stFileUploaderDropzone"], [data-testid="stExpander"] details {
  transition: border-color 140ms, background-color 140ms; }

/* tabs (react-aria): no focus rectangle; the coral underline is the selection indicator */
[data-testid="stTab"], [data-testid="stTab"]:focus, [data-testid="stTab"]:focus-visible,
[data-testid="stTab"][data-focused], [data-testid="stTab"][data-focus-visible] { outline: none !important; box-shadow: none !important; }
[data-testid="stTab"][data-focus-visible] p { text-decoration: underline 2px var(--tq-border-strong); text-underline-offset: 6px; }
[data-testid="stTab"] .react-aria-SelectionIndicator { background: var(--tq-accent) !important; height: 2px !important; }

/* file uploader drop zone */
[data-testid="stFileUploaderDropzone"] { border: 1px dashed var(--tq-border-strong) !important; }
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--tq-accent) !important; }

/* metrics: compact values so labels such as "Processed with warnings" fit */
[data-testid="stMetricValue"] { font-size: 1.5rem !important; line-height: 1.25; }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * { white-space: normal !important;
  text-overflow: clip !important; overflow: visible !important; overflow-wrap: anywhere; }
[data-testid="stMetric"] [data-testid="stTooltipIcon"] svg { color: var(--tq-text-muted) !important; opacity: 1; }

/* images are never filtered or re-coloured */
[data-testid="stImage"], [data-testid="stImage"] img { filter: none !important; }

/* ---------- components (components.py) ---------- */
/* Streamlit gives markdown containers margin-bottom:-1rem to cancel a trailing paragraph margin;
   component HTML has no such margin, so cancel the negative margin or the block overlaps what follows. */
[data-testid="stMarkdownContainer"]:has(> .tq-block) { margin-bottom: 0 !important; }
.tq-overall .tq-raw { display: block; margin-top: 1px; }
.tq-ok { --tq-tone: var(--tq-ok); } .tq-warn { --tq-tone: var(--tq-warn); }
.tq-bad { --tq-tone: var(--tq-bad); } .tq-neutral { --tq-tone: var(--tq-neutral); }
.tq-ico { font-family: "Material Symbols Rounded"; font-weight: normal; font-style: normal; font-size: 1.05em;
  line-height: 1; vertical-align: -0.15em; letter-spacing: normal; text-transform: none; white-space: nowrap;
  font-feature-settings: "liga"; -webkit-font-feature-settings: "liga"; user-select: none; }
.tq-raw { font-size: 0.75rem; color: var(--tq-text-muted); font-weight: 400; }
.tq-muted { color: var(--tq-text-muted); font-size: .8125rem; }

.tq-chip { display: inline-flex; align-items: center; gap: 0.3rem; padding: 0.1rem 0.55rem; border-radius: 999px;
  font-size: 0.8125rem; font-weight: 600; line-height: 1.5; color: var(--tq-tone);
  background: color-mix(in srgb, var(--tq-tone) var(--tq-tint), var(--tq-surface-1));
  border: 1px solid color-mix(in srgb, var(--tq-tone) 35%, transparent); white-space: nowrap; }
.tq-chip .tq-raw { color: inherit; opacity: .8; }

.tq-banner { background: color-mix(in srgb, var(--tq-tone) var(--tq-tint), var(--tq-surface-1));
  border: 1px solid var(--tq-border); border-left: 3px solid var(--tq-tone); border-radius: 12px;
  padding: 14px 18px; margin: 4px 0 8px; }
.tq-banner-label { font-size: 1.3rem; font-weight: 600; color: var(--tq-tone); letter-spacing: -0.01em;
  display: flex; align-items: center; gap: 0.45rem; flex-wrap: wrap; }
.tq-banner-text { color: var(--tq-text); font-size: 0.9375rem; margin-top: 4px; }

.tq-steps { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin: 2px 0 10px; font-size: 0.8125rem; }
.tq-step { display: inline-flex; align-items: center; gap: 6px; color: var(--tq-text-muted); }
.tq-step-dot { width: 18px; height: 18px; border-radius: 50%; display: inline-flex; align-items: center;
  justify-content: center; font-size: 0.6875rem; font-weight: 700; border: 1.5px solid var(--tq-border-strong); }
.tq-step.done { color: var(--tq-text); } .tq-step.done .tq-step-dot { border-color: var(--tq-ok); color: var(--tq-ok); }
.tq-step.current { color: var(--tq-text); font-weight: 600; }
.tq-step.current .tq-step-dot { border-color: var(--tq-accent); background: var(--tq-accent); color: var(--tq-accent-text); }
.tq-step-line { width: 28px; height: 1px; background: var(--tq-border-strong); }

.tq-brand { font-weight: 700; font-size: 1.05rem; letter-spacing: -0.01em; color: var(--tq-text); }
.tq-brand .tq-ico { color: var(--tq-accent); margin-right: 4px; }
.tq-group { font-size: 0.6875rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase;
  color: var(--tq-text-muted); margin: 10px 0 2px; }
.tq-hrow { display: flex; align-items: baseline; gap: 8px; font-size: 0.875rem; line-height: 1.45; color: var(--tq-text); }
.tq-dot { flex: 0 0 auto; width: 8px; height: 8px; border-radius: 50%; background: var(--tq-tone); transform: translateY(-1px); }
.tq-overall { font-weight: 600; font-size: 0.9375rem; }

.tq-empty { border: 1px dashed var(--tq-border-strong); border-radius: 12px; padding: 24px; text-align: center;
  background: var(--tq-surface-1); }
.tq-empty-title { font-size: 1.05rem; font-weight: 600; color: var(--tq-text); margin-bottom: 4px; }
.tq-empty-text { color: var(--tq-text-muted); margin-bottom: 12px; }
.tq-empty-steps { display: inline-flex; gap: 10px; flex-wrap: wrap; justify-content: center; color: var(--tq-text); font-size: 0.875rem; }
.tq-empty-steps b { color: var(--tq-accent); margin-right: 4px; }

/* Ask: answer card, claim cards (3px status edge), dimming, sticky source viewer */
.tq-label { font-size: 0.75rem; font-weight: 600; letter-spacing: .04em; text-transform: uppercase;
  color: var(--tq-text-muted); margin: 2px 0 4px; }
.tq-question { color: var(--tq-text-muted); font-size: 0.9375rem; margin-bottom: 12px; }
.tq-answer { color: var(--tq-text); font-size: 1.0625rem; line-height: 1.6; max-width: 75ch; white-space: pre-wrap; }
/* .stApp prefix: must outrank the light layer's general border-colour rule */
.stApp [class*="st-key-tq_claim_"] { border-left-width: 3px !important; border-left-style: solid !important; }
.stApp [class*="st-key-tq_claim_ok"] { border-left-color: var(--tq-ok) !important; }
.stApp [class*="st-key-tq_claim_warn"] { border-left-color: var(--tq-warn) !important; }
.stApp [class*="st-key-tq_claim_bad"] { border-left-color: var(--tq-bad) !important; }
.stApp [class*="st-key-tq_claim_neutral"] { border-left-color: var(--tq-neutral) !important; }
.st-key-tq_source_ask, .st-key-tq_source_explorer { position: sticky; top: 4rem; z-index: 1;
  animation: tq-panel-in 180ms ease-out; }
@keyframes tq-panel-in { from { opacity: 0; transform: translateX(12px); } to { opacity: 1; transform: none; } }
/* Ask conversation: welcome, composer with the send button inside the box, question bubble */
.tq-welcome { text-align: center; padding: 48px 8px 12px; }
.tq-welcome-title { font-size: 1.875rem; font-weight: 600; letter-spacing: -0.02em; color: var(--tq-text); margin-bottom: 8px; }
.st-key-tq_examples { margin-top: 4px; }
[class*="st-key-tq_example_"] button { border-radius: 999px !important; min-height: 2rem; padding: 4px 14px !important;
  background: transparent !important; border: 1px solid var(--tq-border) !important; color: var(--tq-text-muted) !important; }
[class*="st-key-tq_example_"] button:hover { border-color: var(--tq-accent) !important; color: var(--tq-text) !important; }
[class*="st-key-tq_example_"] button p { font-size: 0.8125rem !important; text-align: left; }
.tq-welcome-text { color: var(--tq-text-muted); font-size: 0.9375rem; max-width: 46rem; margin: 0 auto; }
.tq-welcome-hint { color: var(--tq-text-muted); font-size: 0.875rem; margin: 10px auto 0; }
.tq-welcome-hint b { color: var(--tq-text); font-weight: 600; }
.st-key-tq_composer { position: relative; }
.st-key-tq_composer [data-testid="stTextAreaRootElement"], .st-key-tq_composer textarea { border-radius: 16px !important; }
.st-key-tq_composer [data-testid="stTextAreaRootElement"] { background: var(--tq-surface-2) !important;
  box-shadow: var(--tq-shadow-pop); border-color: var(--tq-border-strong) !important; }
.st-key-tq_composer [data-testid="stTextAreaRootElement"]:focus-within { border-color: var(--tq-accent) !important; }
.st-key-tq_composer textarea { padding: 16px 4.25rem 16px 18px !important; resize: none !important; font-size: 1rem; line-height: 1.5; }
.st-key-tq_composer [data-testid="InputInstructions"] { display: none !important; }
.st-key-tq_composer .st-key-tq_ask_btn { position: absolute; right: 12px; bottom: 12px; z-index: 2; width: auto !important; }
.st-key-tq_composer .st-key-tq_ask_btn button { border-radius: 999px !important; width: 2.5rem; height: 2.5rem;
  min-height: 2.5rem; padding: 0 !important; display: inline-flex; align-items: center; justify-content: center; }
/* icon-only send button: the "Ask" label stays in the DOM for screen readers, visually hidden */
.st-key-tq_ask_btn button [data-testid="stMarkdownContainer"] { position: absolute !important; width: 1px; height: 1px;
  overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
.st-key-tq_ask_btn button kbd, .st-key-tq_ask_btn button [data-testid*="Shortcut"] { display: none !important; }
.tq-pipe { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; max-width: 52rem; margin: 22px auto 0; text-align: left; }
.tq-pipe-step { display: flex; gap: 8px; align-items: flex-start; padding: 10px 12px; border: 1px solid var(--tq-border); border-radius: 8px; background: var(--tq-surface-1); }
.tq-pipe-step .tq-ico { color: var(--tq-accent); flex: none; }
.tq-pipe-step-title { font-size: 0.8125rem; font-weight: 600; color: var(--tq-text); }
.tq-pipe-step-text { font-size: 0.75rem; color: var(--tq-text-muted); line-height: 1.35; }
@media (max-width: 720px) { .tq-pipe { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.tq-composer-hint { text-align: right; font-size: 0.75rem; color: var(--tq-text-muted); margin-top: -6px; }
.tq-qbubble-row { display: flex; justify-content: flex-end; margin: 6px 0 14px; }
.tq-qbubble { max-width: 80%; background: var(--tq-surface-2); border: 1px solid var(--tq-border); color: var(--tq-text);
  border-radius: 16px 16px 4px 16px; padding: 10px 14px; font-size: 0.9375rem; white-space: pre-wrap; overflow-wrap: anywhere; }
.st-key-tq_answer_card .tq-banner { margin-top: 0; }
.tq-verdict { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin: 0 0 12px; }
.tq-verdict .tq-chip { font-size: 0.875rem; padding: 0.15rem 0.65rem; }
.tq-verdict-text { color: var(--tq-text-muted); font-size: 0.875rem; }
.st-key-tq_answer_card .tq-answer { font-size: 1.0625rem; line-height: 1.65; }
.st-key-tq_answer_card { padding: 20px 22px !important; }
/* compact claim rows: smaller notes, numbered citation pills */
.stApp [class*="st-key-tq_claim_"] { gap: 0.5rem !important; padding: 12px 14px !important; }
.stApp [class*="st-key-tq_claim_"] [data-testid="stAlertContainer"] { padding: 8px 12px !important; }
.stApp [class*="st-key-tq_claim_"] [data-testid="stAlertContainer"] p { font-size: 0.8125rem !important; line-height: 1.45; }
.stApp [class*="st-key-tq_claim_"] [data-testid="stCaptionContainer"] { font-size: 0.75rem; }
[class*="st-key-tq_cit_"] button { border-radius: 999px !important; min-height: 1.75rem !important; padding: 2px 12px !important; }
[class*="st-key-tq_cit_"] button p { font-size: 0.8125rem !important; }
/* side panel closed: the split keeps its two columns (stable element tree); the left one takes the width */
[class*="st-key-tq_split_"] [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .tq-panel-closed) > [data-testid="stColumn"]:last-child { display: none !important; }
[class*="st-key-tq_split_"] [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .tq-panel-closed) > [data-testid="stColumn"]:first-child {
  flex: 1 1 100% !important; width: 100% !important; max-width: 100% !important; }
/* Ask with the panel closed: a calm, centred conversation column */
.st-key-tq_split_ask [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .tq-panel-closed) > [data-testid="stColumn"]:first-child {
  max-width: 760px !important; margin: 0 auto !important; }
/* panel header: "Source" and the close button on one line */
[class*="st-key-tq_source_head_"] [data-testid="stHeading"], [class*="st-key-tq_source_head_"] [data-testid="stMarkdownContainer"] { margin: 0 !important; }
[class*="st-key-tq_source_head_"] h4 { padding: 0 !important; margin: 0 !important; }
[class*="st-key-tq_source_head_"] > [data-testid="stElementContainer"]:first-child { flex: 1 1 auto; min-width: 0; }
.tq-src-title { font-weight: 600; font-size: 1rem; color: var(--tq-text); overflow-wrap: anywhere; }
.tq-src-sub { font-size: 0.8125rem; color: var(--tq-text-muted); margin-top: 2px; display: flex; align-items: center;
  gap: 4px; flex-wrap: wrap; }
.tq-src-sub .tq-chip { font-size: 0.75rem; }
[class*="st-key-tq_source_"] [data-testid="stImage"] img { border-radius: 8px; border: 1px solid var(--tq-border); }
[class*="st-key-tq_viewer_close"] button { min-height: 2rem; color: var(--tq-text-muted) !important; }
[class*="st-key-tq_viewer_close"] button:hover { color: var(--tq-text) !important; }
/* header row never wraps: the toggle stays beside the title on narrow screens */
.st-key-tq_header [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; }
.st-key-tq_header [data-testid="stColumn"] { min-width: 0 !important; }
.st-key-tq_header [data-testid="stColumn"]:not(:first-child) { flex: 0 0 auto !important; width: auto !important; }
.tq-hstatus { display: flex; justify-content: flex-end; white-space: nowrap; }
/* ---------- chat-first redesign (2026-12) ---------- */
.tq-logo { display: inline-flex; line-height: 0; flex: none; color: var(--tq-text); }
.tq-brand { display: flex; align-items: center; gap: 10px; font-size: 1.15rem; }
.tq-brand-sub { margin: 2px 0 14px 36px; font-size: 0.75rem; }
.tq-topbar { display: flex; align-items: center; gap: 10px; min-width: 0; }
.tq-topbar-name { font-weight: 650; font-size: 1.2rem; letter-spacing: -0.01em; color: var(--tq-text); }
.tq-topbar-tag { color: var(--tq-text-muted); font-size: 0.875rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.tq-topbar-tag::before { content: "·"; margin-right: 8px; }
/* the sidebar already shows the brand: the top bar shows it only while the sidebar is collapsed */
.stApp:has([data-testid="stSidebar"][data-collapsed="false"]) .tq-topbar { visibility: hidden; }
.st-key-tq_header { padding-bottom: 6px; border-bottom: 1px solid var(--tq-border); margin-bottom: 4px; }
.stMainBlockContainer, [data-testid="stMainBlockContainer"] { padding-top: 3.6rem !important; padding-bottom: 7rem !important; }
/* sidebar */
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top: 1rem; }
.st-key-tq_new_btn button { justify-content: flex-start !important; border-radius: 10px !important; }
.tq-side-label { font-size: 0.6875rem; font-weight: 600; letter-spacing: .07em; text-transform: uppercase;
  color: var(--tq-text-muted); margin: 18px 0 6px 2px; }
[class*="st-key-tq_hist_"] button { justify-content: flex-start !important; text-align: left; min-height: 2rem !important;
  padding: 4px 10px !important; border-radius: 8px !important; color: var(--tq-text-muted) !important; }
[class*="st-key-tq_hist_"] button:hover { background: var(--tq-surface-2) !important; color: var(--tq-text) !important; }
[class*="st-key-tq_hist_"] button:disabled { opacity: 1; background: var(--tq-surface-2) !important; color: var(--tq-text) !important; cursor: default; }
[class*="st-key-tq_hist_"] button p { font-size: 0.8125rem !important; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.tq-side-doc { display: flex; align-items: center; gap: 9px; padding: 5px 4px; font-size: 0.8125rem; color: var(--tq-text);
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.tq-side-doc span:last-child { overflow: hidden; text-overflow: ellipsis; }
.tq-side-hint { padding: 4px; }
.tq-side-about { margin-top: 18px; padding-top: 12px; border-top: 1px solid var(--tq-border); font-size: 0.75rem;
  color: var(--tq-text-muted); line-height: 1.5; }
.tq-side-about a { color: var(--tq-accent) !important; text-decoration: none; }
/* tabs: a compact segmented control */
[data-testid="stTabs"] [role="tablist"] { gap: 4px; border-bottom: none !important; background: var(--tq-surface-1);
  border: 1px solid var(--tq-border); border-radius: 10px; padding: 3px; width: fit-content; }
[data-testid="stTab"] { padding: 4px 14px !important; border-radius: 7px; height: auto !important; }
[data-testid="stTab"][aria-selected="true"] { background: var(--tq-surface-3); }
[data-testid="stTab"] p { font-size: 0.875rem !important; font-weight: 550; }
[data-testid="stTabs"] .react-aria-SelectionIndicator, [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none !important; }
/* sections */
.tq-section { margin: 8px 0 12px; }
.tq-section-title { font-size: 1.35rem; font-weight: 650; letter-spacing: -0.01em; color: var(--tq-text); }
.tq-section-text { color: var(--tq-text-muted); font-size: 0.875rem; margin-top: 2px; }
/* welcome + suggestion cards */
.tq-welcome .tq-logo { margin-bottom: 14px; }
.tq-welcome { padding: 40px 0 4px; }
.tq-welcome .tq-pipe { max-width: none; }
.st-key-tq_examples { max-width: none; margin: 10px 0 0; }
.st-key-tq_scroll_top, [data-testid="stElementContainer"]:has(> .st-key-tq_scroll_top) { display: none !important; }
[class*="st-key-tq_example_"] button { border-radius: 12px !important; min-height: 4.2rem !important; padding: 10px 14px !important;
  justify-content: flex-start !important; background: var(--tq-surface-1) !important; border: 1px solid var(--tq-border) !important;
  color: var(--tq-text-muted) !important; }
[class*="st-key-tq_example_"] button:hover { border-color: var(--tq-accent) !important; background: var(--tq-surface-2) !important; }
[class*="st-key-tq_example_"] button p { font-size: 0.8125rem !important; text-align: left; line-height: 1.4; }
[class*="st-key-tq_example_"] button strong { color: var(--tq-text); font-weight: 600; }
/* assistant turn */
.st-key-tq_answer_card { position: relative; padding: 0 0 0 46px !important; border: none !important; background: transparent !important; }
.tq-avatar { width: 32px; height: 32px; border-radius: 10px; background: var(--tq-surface-2); border: 1px solid var(--tq-border);
  display: inline-flex; align-items: center; justify-content: center; flex: none; }
.tq-avatar-abs { position: absolute; left: 0; top: 0; }
[data-testid="stElementContainer"]:has(.tq-avatar-abs) { position: absolute !important; left: 0; top: 0; width: auto !important; }
.tq-assistant { display: flex; gap: 14px; align-items: flex-start; margin: 4px 0 10px; }
.tq-think { display: flex; flex-direction: column; gap: 7px; padding-top: 5px; }
.tq-think-row { display: flex; align-items: center; gap: 10px; font-size: 0.9rem; color: var(--tq-text-muted); }
.tq-think-row.done { color: var(--tq-text-muted); } .tq-think-row.current { color: var(--tq-text); font-weight: 550; }
.tq-think-row.todo { opacity: .45; }
.tq-think-mark { width: 16px; display: inline-flex; justify-content: center; color: var(--tq-ok); }
.tq-spin { width: 13px; height: 13px; border-radius: 50%; border: 2px solid var(--tq-border-strong); border-top-color: var(--tq-accent);
  animation: tq-spin .8s linear infinite; display: inline-block; }
@keyframes tq-spin { to { transform: rotate(360deg); } }
.tq-upload-status { display: flex; align-items: center; gap: 10px; padding: 10px 12px; border-radius: 8px; font-size: 0.875rem;
  background: var(--tq-surface-2); color: var(--tq-text); margin: 4px 0 8px; }
.tq-upload-status .tq-spin { flex: none; }
.tq-caret { display: inline-block; width: 8px; height: 1.05em; background: var(--tq-accent); margin-left: 2px; vertical-align: -0.15em;
  animation: tq-blink 1s steps(1) infinite; border-radius: 1px; }
@keyframes tq-blink { 50% { opacity: 0; } }
.st-key-tq_answer_card .tq-answer { font-size: 1.0625rem; line-height: 1.7; margin-bottom: 10px; }
.st-key-tq_sources { flex-wrap: wrap !important; }
[class*="st-key-tq_cit_"] button { background: var(--tq-surface-1) !important; border: 1px solid var(--tq-border) !important; }
[class*="st-key-tq_cit_"] button:hover { border-color: var(--tq-accent) !important; }
[class*="st-key-tq_cit_"] button[kind="primary"], [class*="st-key-tq_cit_"] [data-testid="stBaseButton-primary"] {
  background: color-mix(in srgb, var(--tq-accent) 18%, var(--tq-surface-1)) !important; border-color: var(--tq-accent) !important;
  color: var(--tq-text) !important; }
[class*="st-key-tq_cit_ok_"] [data-testid="stIconMaterial"] { color: var(--tq-ok); }
[class*="st-key-tq_cit_bad_"] [data-testid="stIconMaterial"] { color: var(--tq-text-muted); }
[class*="st-key-tq_cit_bad_"] button p { color: var(--tq-text-muted) !important; }
.tq-quote { border-left: 3px solid #f5c400; background: rgba(245,196,0,0.08); padding: 8px 12px; border-radius: 6px;
  font-size: 0.9rem; line-height: 1.5; color: var(--tq-text); margin: 2px 0 6px; }
.st-key-tq_answer_card .tq-draft { color: var(--tq-text-muted); border-left: 2px dashed var(--tq-border);
  padding-left: 12px; font-size: 0.975rem; }
.st-key-tq_split_ask [data-testid="stExpander"] details { border-radius: 12px !important; }
.st-key-tq_split_ask [data-testid="stExpander"] { margin-left: 46px; width: calc(100% - 46px) !important; }
.st-key-tq_split_ask .tq-raw, .tq-hstatus .tq-raw { display: none; }
.tq-footnote { text-align: center; color: var(--tq-text-muted); font-size: 0.75rem; margin: 18px 0 0; opacity: .8; }
/* pinned composer (st.chat_input) */
[data-testid="stBottom"] > div { background: linear-gradient(to bottom, transparent, var(--tq-bg) 28%) !important; }
[data-testid="stBottomBlockContainer"] { background: transparent !important; }
/* one column: the composer is exactly as wide as the 760px conversation column above it */
[data-testid="stBottomBlockContainer"] { max-width: calc(760px + 2rem) !important; padding: 0 1rem 18px !important; }
[data-testid="stChatInput"] { border-radius: 18px !important; background: var(--tq-surface-2) !important;
  border: 1px solid var(--tq-border-strong) !important; box-shadow: var(--tq-shadow-pop); }
[data-testid="stChatInput"]:focus-within { border-color: var(--tq-accent) !important; }
[data-testid="stChatInput"] textarea { font-size: 1rem !important; }
[data-testid="stChatInput"] > div, [data-testid="stChatInput"] [data-baseweb="textarea"], [data-testid="stChatInput"] [data-baseweb="base-input"],
[data-testid="stChatInput"] textarea { background: transparent !important; color: var(--tq-text) !important; border-color: transparent !important; }
[data-testid="stChatInput"] textarea::placeholder { color: var(--tq-text-muted) !important; }
[data-testid="stChatInputSubmitButton"] { background: var(--tq-accent) !important; border-radius: 999px !important; color: var(--tq-accent-text) !important; }
.st-key-tq_ask_conflicts, .st-key-tq_answer_foot { margin-left: 46px; width: calc(100% - 46px) !important; }
.st-key-tq_ask_conflicts [data-testid="stExpander"] { margin-left: 0 !important; width: 100% !important; }
.st-key-tq_ask_conflicts [data-testid="stAlertContainer"] p { font-size: 0.875rem !important; }
[class*="st-key-tq_example_"] button > div, [class*="st-key-tq_hist_"] button > div { width: 100%; justify-content: flex-start !important; }
[class*="st-key-tq_example_"] button [data-testid="stMarkdownContainer"], [class*="st-key-tq_hist_"] button [data-testid="stMarkdownContainer"] { width: 100%; text-align: left !important; }
[class*="st-key-tq_example_"] button p, [class*="st-key-tq_hist_"] button p { text-align: left !important; }
/* Streamlit's own "running" indicator (cycling icon + Stop) is hidden: TrustQA shows its own progress steps */
[data-testid="stStatusWidget"] { display: none !important; }
/* sidebar documents open the reader */
.st-key-tq_papers { margin-top: 18px; }
.tq-papers-label { margin: 0 0 6px !important; }
[class*="st-key-tq_paper_"] button { border-radius: 12px !important; min-height: 3.6rem !important; padding: 8px 14px !important;
  justify-content: flex-start !important; background: transparent !important; }
[class*="st-key-tq_paper_"] button:hover { border-color: var(--tq-accent) !important; background: var(--tq-surface-2) !important; }
[class*="st-key-tq_paper_"] button > div { width: 100%; justify-content: flex-start !important; }
[class*="st-key-tq_paper_"] button [data-testid="stMarkdownContainer"] { width: 100%; text-align: left !important; }
[class*="st-key-tq_paper_"] button p { font-size: 0.8125rem !important; text-align: left !important; line-height: 1.4; color: var(--tq-text-muted); }
[class*="st-key-tq_paper_"] button strong { color: var(--tq-text); font-weight: 600; }
[class*="st-key-tq_paper_"] [data-testid="stIconMaterial"] { color: var(--tq-accent); }
[class*="st-key-tq_sdoc_"] button > div { width: 100%; justify-content: flex-start !important; }
[class*="st-key-tq_sdoc_"] button { justify-content: flex-start !important; min-height: 1.9rem !important; padding: 2px 4px !important; }
[class*="st-key-tq_sdoc_"] button p { font-size: 0.8125rem !important; text-align: left !important; }
[class*="st-key-tq_sdoc_"] [data-testid="stIconMaterial"] { color: var(--tq-ok); }
/* calm conflict card */
.tq-note-amber { border-left: 3px solid #e0a100; background: rgba(224,161,0,0.09); padding: 9px 12px; border-radius: 6px;
  font-size: 0.9rem; line-height: 1.5; color: var(--tq-text); margin: 4px 0 8px; }
.tq-conflict-row { font-size: 0.95rem; color: var(--tq-text); display: flex; flex-direction: column; gap: 2px; }
.tq-conflict-value { font-weight: 600; font-size: 1.05rem; font-variant-numeric: tabular-nums; }
.tq-conflict-text { font-style: italic; }
.tq-conflict-where { font-size: 0.8125rem; color: var(--tq-text-muted); }
[class*="st-key-tq_disagree_"]:not([class*="st-key-tq_disagree_view_"]) > [data-testid="stElementContainer"]:first-child { flex: 1 1 auto; min-width: 0; }
[class*="st-key-tq_disagree_"]:not([class*="st-key-tq_disagree_view_"]) { flex-wrap: nowrap !important; padding: 8px 12px; border: 1px solid var(--tq-border, rgba(128,128,128,0.25)); border-radius: 10px; }
.tq-reader-summary { color: var(--tq-text-muted); font-size: 0.85rem; line-height: 1.45; margin: 0 0 6px; }
/* uniform cards */
.st-key-tq_upload_card { border-radius: 14px !important; }
[data-testid="stExpander"] summary p { font-size: 0.9rem !important; }
/* top alignment (wide screens): the app's header row shares the 60px strip of Streamlit's own toolbar, and the
   sidebar brand sits on the same line as the collapse button, so nothing floats an inch below the top */
@media (min-width: 900px) {
  [data-testid="stHeader"] { background: transparent !important; }
  [data-testid="stHeader"], [data-testid="stHeader"] * { pointer-events: none !important; }
  [data-testid="stHeader"] button, [data-testid="stHeader"] button *, [data-testid="stHeader"] a, [data-testid="stHeader"] a *,
  [data-testid="stToolbarActionButton"], [data-testid="stToolbarActionButton"] * { pointer-events: auto !important; }
  .stMainBlockContainer, [data-testid="stMainBlockContainer"] { padding-top: 0.55rem !important; }
  .st-key-tq_header { min-height: 44px; }
  /* leave room for the ⋮ menu, and on Streamlit Cloud for Share / star / edit / GitHub */
  .st-key-tq_header { padding-right: 1.5rem; }
  .stApp:has([data-testid="stToolbarActionButton"]) .st-key-tq_header { padding-right: 11rem; }
  [data-testid="stSidebarHeader"] { margin-bottom: -60px; pointer-events: none; position: relative; z-index: 2; }
  [data-testid="stSidebarHeader"] button { pointer-events: auto; }
  [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top: 16px !important; }
}
/* header health chip: hover explains it */
.tq-tip { position: relative; display: inline-flex; cursor: help; }
.tq-tip:hover::after { content: attr(data-tip); position: absolute; top: calc(100% + 8px); right: 0; z-index: 1000;
  width: max-content; max-width: 300px; white-space: normal; text-align: left; font-size: 0.8125rem; line-height: 1.45;
  padding: 8px 12px; border-radius: 10px; background: var(--tq-surface-3); color: var(--tq-text);
  border: 1px solid var(--tq-border-strong); box-shadow: var(--tq-shadow-pop); }
/* chrome: Streamlit's Deploy button is not part of this app */
[data-testid="stAppDeployButton"] { display: none !important; }
/* tab overflow arrows: the native fade is hard-wired to the dark background */
[data-testid="stTabsScrollRight"] { background-image: linear-gradient(to right, transparent, var(--tq-bg) 40%) !important; color: var(--tq-text-muted) !important; }
[data-testid="stTabsScrollLeft"] { background-image: linear-gradient(to left, transparent, var(--tq-bg) 40%) !important; color: var(--tq-text-muted) !important; }

@media (max-width: 900px) {
  .st-key-tq_source_ask, .st-key-tq_source_explorer { position: static; }
  .st-key-tq_header [data-testid="stHeading"] h1 { font-size: 1.375rem; }
  .tq-banner { padding: 12px 14px; } .tq-banner-label { font-size: 1.125rem; }
  .tq-steps { flex-direction: column; align-items: flex-start; } .tq-step-line { display: none; }
}
/* phones: the source panel becomes a bottom sheet (visible without scrolling; X stays at its top) */
@media (max-width: 640px) {
  .st-key-tq_source_ask, .st-key-tq_source_explorer {
    position: fixed !important; left: 0 !important; right: 0 !important; bottom: 0 !important; top: auto !important;
    width: auto !important; max-height: 62vh; overflow-y: auto; z-index: 1000 !important;
    border-radius: 16px 16px 0 0 !important; background: var(--tq-surface-1) !important;
    box-shadow: 0 -2px 16px color-mix(in srgb, var(--tq-text) 18%, transparent) !important;
    animation: tq-sheet-in 200ms ease-out; }
  [class*="st-key-tq_source_head_"] { position: sticky; top: -1px; z-index: 2; background: var(--tq-surface-1);
    padding-top: 4px; padding-bottom: 4px; }
  [data-testid="stMainBlockContainer"]:has(.st-key-tq_source_ask, .st-key-tq_source_explorer) { padding-bottom: 64vh !important; }
  .tq-welcome { padding-top: 24px; } .tq-welcome-title { font-size: 1.5rem; }
  .tq-qbubble { max-width: 92%; }
}
@keyframes tq-sheet-in { from { opacity: 0; transform: translateY(24px); } to { opacity: 1; transform: none; } }
/* ---------- product redesign v2 (2026-12-20, mockups in the project files) ---------- */
.stApp, .stApp button, .stApp input, .stApp textarea { font-family: Inter, "Segoe UI", system-ui, -apple-system, sans-serif; }
.stApp { -webkit-font-smoothing: antialiased; }
.tq-display, .tq-welcome-title, .st-key-tq_answer_card .tq-answer, .tq-nc-title { font-family: "Inter Tight", Inter, system-ui, sans-serif; }
[data-testid="stSidebar"] { background: var(--tq-sidebar) !important; border-right: 1px solid var(--tq-border); }
/* primary actions: the brand gradient */
[data-testid="stBaseButton-primary"], [data-testid="stChatInputSubmitButton"] {
  background: linear-gradient(135deg, var(--tq-accent), var(--tq-accent-2)) !important; border-color: transparent !important;
  color: var(--tq-accent-text) !important; box-shadow: 0 6px 20px -8px color-mix(in srgb, var(--tq-accent) 70%, transparent); }
[data-testid="stBaseButton-primary"]:hover:not(:disabled) { filter: brightness(1.06); border-color: transparent !important;
  background: linear-gradient(135deg, var(--tq-accent), var(--tq-accent-2)) !important; }
[data-testid="stChatInputSubmitButton"] svg { color: var(--tq-accent-text) !important; }
[data-testid="stChatInput"] { border-radius: 16px !important; background: var(--tq-surface-1) !important;
  border: 1px solid var(--tq-border-strong) !important; }
/* header: "How it works" link beside the health chip */
.tq-hstatus { align-items: center; gap: 16px; }
.tq-howlink { display: inline-flex; align-items: center; gap: 4px; font-size: 0.8125rem; font-weight: 500;
  color: var(--tq-text-muted) !important; text-decoration: none !important; }
.tq-howlink:hover { color: var(--tq-text) !important; }
.tq-howlink .tq-ico { font-size: 0.95em; }
.st-key-tq_header { border-bottom: none !important; }
/* tabs: quieter segmented control */
[data-testid="stTabs"] [role="tablist"] { background: color-mix(in srgb, var(--tq-text) 4%, transparent);
  border: 1px solid var(--tq-border); }
[data-testid="stTab"][aria-selected="true"] { background: color-mix(in srgb, var(--tq-text) 8%, transparent); }
/* welcome */
.tq-welcome { position: relative; padding: 56px 0 8px; }
.tq-welcome-glow { position: absolute; left: 50%; top: -10px; width: 620px; height: 320px; transform: translateX(-50%);
  background: radial-gradient(closest-side, color-mix(in srgb, var(--tq-accent) 17%, transparent), transparent);
  pointer-events: none; }
.tq-mark { position: relative; width: 60px; height: 60px; margin: 0 auto; border-radius: 16px; display: flex;
  align-items: center; justify-content: center; background: linear-gradient(180deg, var(--tq-surface-3), var(--tq-surface-1));
  border: 1px solid var(--tq-border-strong); box-shadow: 0 10px 40px -10px color-mix(in srgb, var(--tq-accent) 55%, transparent); }
.tq-welcome .tq-mark .tq-logo { margin: 0; }
.tq-welcome-title { position: relative; font-size: 2.6rem; font-weight: 650; letter-spacing: -0.035em; line-height: 1.1;
  margin: 26px 0 12px; }
.tq-welcome-title em { font-style: normal; background: linear-gradient(135deg, var(--tq-accent), var(--tq-accent-2));
  -webkit-background-clip: text; background-clip: text; color: transparent; }
.tq-welcome-text { position: relative; font-size: 1rem; }
.tq-trust { position: relative; display: flex; justify-content: center; gap: 22px; flex-wrap: wrap; margin-top: 18px;
  font-size: 0.8125rem; color: var(--tq-text-muted); }
.tq-trust span { display: inline-flex; align-items: center; gap: 6px; }
.tq-trust .tq-ico { color: var(--tq-ok); }
.st-key-tq_examples { margin-top: 34px !important; }
[class*="st-key-tq_example_"] button { border-radius: 14px !important; min-height: 4.6rem !important; padding: 14px 16px !important;
  border: 1px solid var(--tq-border) !important; background: var(--tq-surface-1) !important; align-items: flex-start !important;
  transition: border-color 160ms, transform 160ms, background-color 160ms; }
[class*="st-key-tq_example_"] button:hover { transform: translateY(-1px); border-color: color-mix(in srgb, var(--tq-accent) 60%, transparent) !important; }
[class*="st-key-tq_example_"] button > div { gap: 12px !important; align-items: flex-start !important; }
[class*="st-key-tq_example_"] [data-testid="stIconMaterial"] { color: var(--tq-accent); font-size: 1.15rem; margin-top: 2px; }
[class*="st-key-tq_example_"] button p { font-size: 0.8125rem !important; line-height: 1.45; }
[class*="st-key-tq_example_"] button strong { font-size: 0.875rem; }
/* question bubble */
.tq-qbubble { background: var(--tq-surface-2); border: none; padding: 11px 16px; font-size: 0.95rem; }
/* assistant turn: fades in, answer first */
.st-key-tq_answer_card { padding: 0 0 0 48px !important; animation: tq-rise 260ms ease-out; }
@keyframes tq-rise { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
.tq-avatar { width: 32px; height: 32px; border-radius: 10px; background: linear-gradient(180deg, var(--tq-surface-3), var(--tq-surface-1));
  border: 1px solid var(--tq-border-strong); }
.tq-verdict { gap: 10px; margin: 4px 0 14px; }
.tq-pill { display: inline-flex; align-items: center; gap: 5px; border-radius: 999px; font-size: 0.78rem; font-weight: 600;
  padding: 3px 10px 3px 8px; line-height: 1.4; color: var(--tq-tone);
  background: color-mix(in srgb, var(--tq-tone) var(--tq-tint), transparent);
  box-shadow: inset 0 0 0 1px color-mix(in srgb, var(--tq-tone) 26%, transparent); }
.tq-pill .tq-raw { display: none; }
.tq-pill.tq-neutral { color: var(--tq-text); }
.tq-verdict-meta { color: var(--tq-text-muted); font-size: 0.8125rem; }
.st-key-tq_answer_card .tq-answer { font-size: 1.3rem; line-height: 1.55; letter-spacing: -0.012em; font-weight: 450;
  color: var(--tq-text); margin-bottom: 16px; }
.st-key-tq_answer_card .tq-answer.tq-draft { font-size: 1rem; color: var(--tq-text-muted); }
.tq-cite { display: inline-flex; align-items: center; justify-content: center; min-width: 20px; height: 20px; padding: 0 6px;
  margin-left: 5px; border-radius: 6px; vertical-align: 3px; font-size: 0.72rem; font-weight: 650;
  font-family: "JetBrains Mono", monospace; letter-spacing: 0; color: var(--tq-accent);
  background: color-mix(in srgb, var(--tq-accent) 15%, transparent); }
/* source buttons: quiet cards; the open one is tinted */
[class*="st-key-tq_cit_"] button { border-radius: 12px !important; min-height: 2.6rem !important; padding: 6px 14px !important;
  background: var(--tq-surface-1) !important; border: 1px solid var(--tq-border) !important; }
[class*="st-key-tq_cit_"] button:hover { border-color: color-mix(in srgb, var(--tq-accent) 55%, transparent) !important; }
[class*="st-key-tq_cit_"] button[kind="primary"], [class*="st-key-tq_cit_"] [data-testid="stBaseButton-primary"] {
  background: color-mix(in srgb, var(--tq-accent) 8%, var(--tq-surface-1)) !important; box-shadow: none !important;
  border-color: color-mix(in srgb, var(--tq-accent) 45%, transparent) !important; color: var(--tq-text) !important; filter: none; }
/* "Show the proof": a quiet link that opens into the full checking details */
.st-key-tq_proof { margin-left: 48px; width: calc(100% - 48px) !important; }
.st-key-tq_split_ask .st-key-tq_proof [data-testid="stExpander"] { margin-left: 0 !important; width: 100% !important; }
.st-key-tq_proof [data-testid="stExpander"] details { border: none !important; background: transparent !important; }
.st-key-tq_proof [data-testid="stExpander"] details[open] { border: 1px solid var(--tq-border) !important;
  background: var(--tq-surface-1) !important; }
.st-key-tq_proof [data-testid="stExpander"] summary { padding: 4px 0 !important; width: fit-content; }
.st-key-tq_proof [data-testid="stExpander"] details[open] summary { padding: 10px 14px !important; }
.st-key-tq_proof [data-testid="stExpander"] summary p { font-size: 0.8125rem !important; color: var(--tq-text-muted); }
.st-key-tq_proof [data-testid="stExpander"] summary:hover p { color: var(--tq-text); }
.st-key-tq_proof [data-testid="stExpander"] summary [data-testid="stIconMaterial"] { color: var(--tq-ok); }
/* "not in your documents" card */
.tq-nc { padding: 20px 22px; border-radius: 14px; background: var(--tq-surface-1); border: 1px solid var(--tq-border); }
.tq-nc-title { font-size: 1.2rem; font-weight: 600; letter-spacing: -0.015em; color: var(--tq-text); }
.tq-nc-text { color: var(--tq-text-muted); font-size: 0.92rem; line-height: 1.6; margin-top: 8px; }
.tq-nc-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; }
.tq-nc-chips span { font-size: 0.75rem; color: var(--tq-text-muted); padding: 4px 9px; border-radius: 7px;
  background: color-mix(in srgb, var(--tq-text) 4%, transparent); border: 1px solid var(--tq-border); }
/* source panel: soft card, amber quote, no heavy frame */
.st-key-tq_source_ask, .st-key-tq_source_explorer { background: var(--tq-sidebar) !important; border-color: var(--tq-border) !important;
  border-radius: 16px !important; }
.tq-quote { border-left: 3px solid var(--tq-warn); background: color-mix(in srgb, var(--tq-warn) 13%, transparent);
  border-radius: 10px; padding: 12px 14px; font-size: 0.92rem; }
.tq-label { letter-spacing: .1em; font-family: "JetBrains Mono", monospace; font-size: 0.68rem; }
[class*="st-key-tq_source_"] [data-testid="stImage"] img { border-radius: 12px; border: none; }
/* sidebar */
.tq-side-link { display: flex; align-items: center; gap: 8px; margin-top: 14px; padding: 9px 10px; border-radius: 10px;
  font-size: 0.8125rem; color: var(--tq-text) !important; text-decoration: none !important;
  background: color-mix(in srgb, var(--tq-accent) 9%, transparent);
  border: 1px solid color-mix(in srgb, var(--tq-accent) 25%, transparent); }
.tq-side-link .tq-ico { color: var(--tq-accent); }
.tq-side-link:hover { background: color-mix(in srgb, var(--tq-accent) 14%, transparent); }
[data-testid="stSidebar"] .st-key-tq_new_btn button { background: color-mix(in srgb, var(--tq-text) 4%, transparent) !important;
  border: 1px solid var(--tq-border) !important; }
@media (max-width: 720px) { .tq-welcome-title { font-size: 1.9rem; } .st-key-tq_answer_card .tq-answer { font-size: 1.12rem; } }
/* ---------- upload in the chat (2026-12-20) ---------- */
/* the chat box: a pill with the paperclip on the left and a round send button on the right */
[data-testid="stChatInput"] { border-radius: 26px !important; padding: 0 !important; background: var(--tq-surface-1) !important;
  border: 1px solid var(--tq-border-strong) !important; box-shadow: 0 24px 60px -24px rgba(0,0,0,.9) !important;
  transition: border-color 160ms, box-shadow 160ms; }
[data-testid="stChatInput"]:focus-within { border-color: color-mix(in srgb, var(--tq-accent) 55%, transparent) !important;
  box-shadow: 0 0 0 4px color-mix(in srgb, var(--tq-accent) 10%, transparent), 0 24px 60px -24px color-mix(in srgb, var(--tq-accent) 35%, transparent) !important; }
[data-testid="stChatInput"] > div { padding: 7px 7px 7px 8px !important; }
[data-testid="stChatInput"] textarea { font-size: 0.97rem !important; padding-top: 9px !important; padding-bottom: 9px !important; min-height: 40px !important; }
[data-testid="stChatInputSubmitButton"] { width: 40px !important; height: 40px !important; min-width: 40px; border-radius: 999px !important; }
[data-testid="stChatInputSubmitButton"]:disabled { background: color-mix(in srgb, var(--tq-text) 8%, transparent) !important; box-shadow: none !important; opacity: .7; }
[data-testid="stChatInputSubmitButton"]:disabled svg { color: var(--tq-text-muted) !important; }
[data-testid="stChatInputFileUploadButton"] { width: 40px !important; height: 40px !important; border-radius: 999px !important;
  background: color-mix(in srgb, var(--tq-text) 5%, transparent) !important; color: var(--tq-text-muted) !important; }
[data-testid="stChatInputFileUploadButton"] .stTooltipHoverTarget, [data-testid="stChatInputFileUploadButton"] button {
  width: 40px !important; height: 40px !important; display: flex !important; align-items: center; justify-content: center;
  padding: 0 !important; margin: 0 !important; border-radius: 999px !important; color: inherit !important; background: transparent !important; }
[data-testid="stChatInputFileUploadButton"] button svg { display: none !important; }
[data-testid="stChatInputFileUploadButton"] button::before { content: "attach_file"; font-family: "Material Symbols Rounded";
  font-size: 21px; line-height: 1; transform: rotate(45deg); font-feature-settings: "liga"; -webkit-font-feature-settings: "liga"; }
[data-testid="stChatInputFileUploadButton"]:hover { color: var(--tq-text) !important; background: color-mix(in srgb, var(--tq-text) 9%, transparent) !important; }
[data-testid="stChatUploadedFiles"], [data-testid="stChatInput"] [data-testid*="UploadedFile"] { padding: 4px 4px 2px !important; }
[data-testid="stChatInput"] [data-testid="stChatUploadedFile"] { border-radius: 14px !important; background: var(--tq-surface-2) !important;
  border: 1px solid var(--tq-border-strong) !important; }
[data-testid="stBottomBlockContainer"]::after { content: "Attach a PDF with the paperclip (up to 50 MB), or ask about the sample papers.";
  display: block; text-align: center; font-size: 0.72rem; color: var(--tq-text-muted); opacity: .75; margin-top: 8px; }
/* "Upload your own PDF" card (same look as the example cards; a click opens the paperclip's file picker) */
.tq-upload-card { display: flex; gap: 12px; align-items: flex-start; box-sizing: border-box; height: 5.6rem; padding: 14px 16px; border-radius: 14px;
  cursor: pointer; border: 1px solid var(--tq-border); background: var(--tq-surface-1); transition: border-color 160ms, transform 160ms; }
.tq-upload-card:hover { transform: translateY(-1px); border-color: color-mix(in srgb, var(--tq-accent) 60%, transparent); }
.st-key-tq_examples [data-testid="stHorizontalBlock"] { align-items: stretch !important; }
[class*="st-key-tq_example_"] button { box-sizing: border-box; height: 5.6rem !important; min-height: 5.6rem !important; align-items: flex-start !important; }
[class*="st-key-tq_example_"] button p { white-space: normal !important; overflow: visible !important; text-overflow: clip !important; }
[class*="st-key-tq_example_"] button > div { align-items: flex-start !important; height: 100%; }
[class*="st-key-tq_example_"] button span[data-has-shortcut] { display: flex !important; align-items: flex-start !important; gap: 12px !important; }
[class*="st-key-tq_example_"] button [data-testid="stIconMaterial"] { margin-top: 1px !important; }
.tq-upload-card .tq-ico { color: var(--tq-accent); font-size: 1.15rem; margin-top: 1px; }
.tq-upload-card b { display: block; font-size: 0.875rem; font-weight: 600; color: var(--tq-text); }
.tq-upload-card div span { display: block; font-size: 0.8125rem; color: var(--tq-text-muted); line-height: 1.45; }
/* the visitor's turn: attached files above the question */
.tq-qbubble-row { flex-direction: column; align-items: flex-end; gap: 8px; }
.tq-fchip { display: inline-flex; align-items: center; gap: 10px; padding: 8px 14px 8px 8px; border-radius: 14px; background: var(--tq-surface-2); max-width: 80%; }
.tq-fchip-ico { width: 34px; height: 38px; flex: none; display: inline-flex; align-items: center; justify-content: center; }
.tq-fchip-ico svg { filter: drop-shadow(0 2px 6px rgba(226,53,58,.35)); }
.tq-fchip b { display: block; font-size: 0.8125rem; font-weight: 550; color: var(--tq-text); overflow-wrap: anywhere; }
.tq-fchip small { display: block; font-size: 0.72rem; color: var(--tq-text-muted); }
/* processing card */
.tq-proc { flex: 1; border-radius: 16px; background: var(--tq-surface-1); border: 1px solid var(--tq-border); padding: 16px 18px; animation: tq-rise 260ms ease-out; }
.tq-proc-title { display: flex; align-items: center; gap: 10px; font-weight: 600; font-size: 0.95rem; color: var(--tq-text); }
.tq-proc-bad .tq-proc-title .tq-ico { color: var(--tq-bad); }
.tq-proc-bar { height: 5px; border-radius: 3px; background: color-mix(in srgb, var(--tq-text) 7%, transparent); margin: 12px 0 12px; overflow: hidden; position: relative; }
.tq-proc-bar b { position: absolute; top: 0; bottom: 0; width: 38%; border-radius: 3px;
  background: linear-gradient(90deg, var(--tq-accent), var(--tq-accent-2)); box-shadow: 0 0 12px color-mix(in srgb, var(--tq-accent) 60%, transparent);
  animation: tq-indeterminate 1.4s ease-in-out infinite; }
@keyframes tq-indeterminate { from { left: -38%; } to { left: 100%; } }
.tq-proc .tq-think-row { padding: 3px 0; font-size: 0.875rem; }
.tq-proc .tq-think-row.todo .tq-think-mark { color: var(--tq-text-muted); }
.tq-proc-note { margin-top: 10px; font-size: 0.8rem; color: var(--tq-text-muted); line-height: 1.5; }
.tq-proc-ok { padding: 14px 18px; }
.tq-added { display: flex; align-items: center; gap: 7px; font-size: 0.8125rem; color: var(--tq-ok); margin: 0 0 10px; }
.tq-proc-ok .tq-added { font-size: 0.92rem; margin: 0; }
/* sidebar: your PDFs (delete via a small popover) and the "New" tag */
[class*="st-key-tq_mine_"] { flex-wrap: nowrap !important; }
[class*="st-key-tq_mine_"] > div:first-child { flex: 1 1 auto; min-width: 0; }
[class*="st-key-tq_del_pop_"] button { min-height: 1.9rem !important; padding: 0 6px !important; border: none !important;
  background: transparent !important; color: var(--tq-text-muted) !important; opacity: .55; }
[class*="st-key-tq_del_pop_"] button:hover { opacity: 1; color: var(--tq-bad) !important; }
[class*="st-key-tq_del_pop_"] button [data-testid="stIconMaterial"] { color: inherit !important; font-size: 1rem; }
[class*="st-key-tq_del_pop_"] button svg[class*="Chevron"], [class*="st-key-tq_del_pop_"] button > div > div:last-child:empty { display: none; }
[class*="st-key-tq_mydoc_"] [data-testid="stIconMaterial"] { color: var(--tq-accent) !important; }
/* sidebar to match the mockup: compact rows, grey icons, count on the right, footer pinned to the bottom */
[data-testid="stSidebar"] .tq-brand-sub { display: none; }
[class*="st-key-tq_doc_"] button, [class*="st-key-tq_mydoc_"] button, [class*="st-key-tq_hist_"] button {
  min-height: 2.15rem !important; padding: 4px 10px !important; border-radius: 9px !important; }
[class*="st-key-tq_doc_"] button:hover, [class*="st-key-tq_mydoc_"] button:hover, [class*="st-key-tq_hist_"] button:hover {
  background: var(--tq-surface-2) !important; }
[class*="st-key-tq_doc_"] [data-testid="stIconMaterial"] { color: var(--tq-text-muted) !important; }
[class*="st-key-tq_doc_"] button p, [class*="st-key-tq_mydoc_"] button p, [class*="st-key-tq_hist_"] button p { font-size: 0.9rem !important; }
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] { gap: 2px; }
[data-testid="stSidebar"] .st-key-tq_new_btn { margin-bottom: 6px; }
.tq-side-label { display: flex; justify-content: space-between; align-items: center; margin-top: 18px !important; }
.tq-side-label span:last-child { letter-spacing: 0; }
[data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] { min-height: calc(100vh - 5.5rem); }
[data-testid="stLayoutWrapper"]:has(> .st-key-tq_side_foot) { margin-top: auto !important; }
.st-key-tq_side_foot { padding-top: 10px; border-top: 1px solid var(--tq-border); gap: 2px !important; }
.st-key-tq_side_foot .tq-side-link { background: transparent !important; border: none !important; box-shadow: none !important;
  padding: 6px 10px !important; color: var(--tq-text-muted) !important; font-size: 0.9rem; }
.st-key-tq_side_foot .tq-side-link:hover { color: var(--tq-text) !important; }
.st-key-tq_side_foot [data-testid="stExpander"] details { border: none !important; background: transparent !important; box-shadow: none !important; }
.st-key-tq_side_foot [data-testid="stExpander"] summary { padding: 6px 10px !important; font-size: 0.9rem; color: var(--tq-text-muted) !important; }
.st-key-tq_side_foot [data-testid="stExpander"] summary [data-testid="stIconMaterial"] { font-size: 0.7rem !important; }
.st-key-tq_side_foot summary [data-testid="stExpanderIcon"] { font-size: 0.75rem !important; font-variation-settings: "FILL" 1; }
[data-testid="stSidebar"] .st-key-tq_health_ok summary [data-testid="stExpanderIcon"] { color: var(--tq-ok) !important; }
[data-testid="stSidebar"] .st-key-tq_health_warn summary [data-testid="stExpanderIcon"] { color: var(--tq-warn) !important; }
/* answer first: a small verdict tag and "Check sources" under the answer */
.st-key-tq_vrow { margin-top: -10px; gap: 16px !important; }
.st-key-tq_vrow .tq-block, .st-key-tq_vrow [data-testid="stMarkdownContainer"] p { margin: 0 !important; }
.st-key-tq_vrow [data-testid="stElementContainer"] { margin: 0 !important; }
.st-key-tq_check_sources button span[data-has-shortcut] { display: inline-flex !important; flex-direction: row-reverse; align-items: center !important; gap: 2px; height: 100%; }
.st-key-tq_check_sources button > div { height: 100%; display: flex; align-items: center !important; }
.st-key-tq_check_sources button [data-testid="stMarkdownContainer"] { display: flex; align-items: center; height: 100%; }
.st-key-tq_check_sources button [data-testid="stMarkdownContainer"] p { margin: 0 !important; padding: 0 !important; }
.st-key-tq_sources button { min-height: 2rem !important; padding: 2px 10px !important; }
.st-key-tq_sources button p { font-size: 0.8rem !important; }
.st-key-tq_vrow > div { width: auto !important; flex: 0 0 auto !important; }
.tq-vtag { display: inline-flex; align-items: center; height: 1.8rem; line-height: 1; gap: 5px; font-size: 0.8125rem; font-weight: 550; color: var(--tq-tone, var(--tq-ok)); }
.tq-vtag.tq-ok { color: var(--tq-ok); } .tq-vtag.tq-warn { color: var(--tq-warn); } .tq-vtag.tq-bad { color: var(--tq-bad); }
.tq-vtag.tq-neutral { color: var(--tq-text-muted); }
.tq-vtag .tq-ico { font-size: 1rem; }
.tq-vtag .tq-raw { display: none; }
.st-key-tq_check_sources button { min-height: 1.8rem !important; height: 1.8rem; padding: 0 4px !important; align-items: center !important; color: var(--tq-accent) !important; }
.st-key-tq_check_sources button p { font-size: 0.8125rem !important; line-height: 1 !important; margin: 0 !important; font-weight: 600; color: var(--tq-accent) !important; }
.st-key-tq_check_sources button [data-testid="stIconMaterial"] { color: var(--tq-accent) !important; font-size: 1rem; }
.st-key-tq_check_sources button:hover p { text-decoration: underline; }
.tq-think-note { margin: 6px 0 0 26px; font-size: 0.8rem; color: var(--tq-text-muted); }
/* smooth transitions: no grey "stale" flash while the server redraws; the current screen fades out the moment a
   question is sent (class set in the browser, see SCROLL_TOP_JS); new elements fade in as they arrive */
[data-stale="true"] { opacity: 1 !important; transition: none !important; }
.tq-welcome, .st-key-tq_examples, .st-key-tq_answer_card, .st-key-tq_proof, .tq-qbubble-row, .tq-nc {
  transition: opacity 220ms ease, transform 220ms ease; }
.tq-leaving .tq-welcome, .tq-leaving .st-key-tq_examples, .tq-leaving .st-key-tq_answer_card, .tq-leaving .st-key-tq_proof,
.tq-leaving .tq-qbubble-row, .tq-leaving .tq-nc, .tq-leaving [class*="st-key-tq_split_"] [data-testid="stColumn"]:nth-child(2) {
  opacity: 0 !important; transform: translateY(-6px); pointer-events: none; }
@keyframes tq-in { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
[data-testid="stMainBlockContainer"] [data-testid="stElementContainer"]:has(.tq-think) { animation: tq-in 300ms ease-out both; }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
"""

# --------------------------------------------------------------------------- light layer over native dark
LIGHT_CSS = """
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stHeader"] {
  background: var(--tq-bg) !important; color: var(--tq-text) !important; }
@media (min-width: 900px) { .stApp [data-testid="stHeader"] { background: transparent !important; } }
[data-testid="stSidebar"], [data-testid="stSidebarContent"] { background: var(--tq-surface-1) !important; color: var(--tq-text) !important; }
[data-testid="stSidebar"] { border-right: 1px solid var(--tq-border); }
[data-testid="stToolbar"], [data-testid="stToolbar"] button, [data-testid="stSidebar"] button svg { color: var(--tq-text-muted) !important; }

/* text */
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] strong, [data-testid="stMarkdownContainer"] h1, [data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3, [data-testid="stMarkdownContainer"] h4, [data-testid="stHeading"] *,
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p, [data-testid="stCheckbox"] p { color: var(--tq-text) !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--tq-text-muted) !important; }
[data-testid="stMarkdownContainer"] blockquote { border-left-color: var(--tq-border-strong) !important; }
[data-testid="stMarkdownContainer"] code { background: var(--tq-surface-2) !important; color: var(--tq-text) !important; }
[data-testid="stMarkdownContainer"] .tq-chip, [data-testid="stMarkdownContainer"] .tq-banner-label,
[data-testid="stMarkdownContainer"] .tq-chip *, [data-testid="stMarkdownContainer"] .tq-banner-label * { color: var(--tq-tone) !important; }
[data-testid="stMarkdownContainer"] .tq-raw, [data-testid="stMarkdownContainer"] .tq-muted,
[data-testid="stMarkdownContainer"] .tq-group, [data-testid="stMarkdownContainer"] .tq-empty-text,
[data-testid="stMarkdownContainer"] .tq-label, [data-testid="stMarkdownContainer"] .tq-question { color: var(--tq-text-muted) !important; }
[data-testid="stMarkdownContainer"] .tq-step.current .tq-step-dot { color: var(--tq-accent-text) !important; }
[data-testid="stMarkdownContainer"] .tq-empty-steps b, [data-testid="stMarkdownContainer"] .tq-brand .tq-ico { color: var(--tq-accent) !important; }

/* text area, text input, number input, selectbox (react-aria ComboBox) */
[data-testid="stTextAreaRootElement"], [data-testid="stTextInputRootElement"], [data-testid="stNumberInputContainer"],
.react-aria-ComboBox [role="group"],
[data-testid="stTextArea"] textarea, [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input {
  background-color: var(--tq-surface-2) !important; border-color: var(--tq-border) !important; }
[data-testid="stTextArea"] textarea, [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
.react-aria-ComboBox input[role="combobox"] {
  color: var(--tq-text) !important; -webkit-text-fill-color: var(--tq-text) !important; caret-color: var(--tq-text) !important; }
.react-aria-ComboBox input[role="combobox"] { background: transparent !important; }
.react-aria-ComboBox button svg, [data-testid="stNumberInput"] button svg { color: var(--tq-text-muted) !important; }
[data-testid="stNumberInput"] button { background-color: var(--tq-surface-2) !important; border-color: var(--tq-border) !important; }
[data-testid="stTextArea"] textarea::placeholder, [data-testid="stTextInput"] input::placeholder,
[data-testid="stNumberInput"] input::placeholder, .react-aria-ComboBox input::placeholder {
  color: var(--tq-text-muted) !important; -webkit-text-fill-color: var(--tq-text-muted) !important; opacity: 1; }
[data-testid="stTextAreaRootElement"]:focus-within, [data-testid="stTextInputRootElement"]:focus-within,
[data-testid="stNumberInputContainer"]:focus-within, .react-aria-ComboBox [role="group"]:focus-within {
  border-color: var(--tq-accent) !important; }
[data-testid="stSelectboxVirtualDropdown"], [data-testid="stSelectboxVirtualDropdown"] [role="listbox"] {
  background-color: var(--tq-surface-1) !important; color: var(--tq-text) !important;
  border: 1px solid var(--tq-border) !important; box-shadow: var(--tq-shadow); }
[data-testid="stSelectboxVirtualDropdown"] [role="listbox"] { border: none !important; }
[role="option"], [role="option"] * { color: var(--tq-text) !important; background-color: transparent; }
[role="option"]:hover, [role="option"][data-focused], [role="option"][data-hovered] { background-color: var(--tq-surface-3) !important; }
[role="option"][data-selected] { background-color: var(--tq-surface-2) !important; font-weight: 600; }

/* checkbox box (react-aria: the div right after the visually hidden input) */
[data-testid="stCheckbox"] label > span + div { background-color: var(--tq-surface-1) !important;
  border: 1px solid var(--tq-border-strong) !important; }
[data-testid="stCheckbox"] label:has(input:checked) > span + div { background-color: var(--tq-accent) !important;
  border-color: var(--tq-accent) !important; color: var(--tq-accent-text) !important; }

/* file uploader */
[data-testid="stFileUploaderDropzone"] { background: var(--tq-surface-2) !important; }
[data-testid="stFileUploader"] span, [data-testid="stFileUploader"] div { color: var(--tq-text) !important; }
[data-testid="stFileUploader"] small { color: var(--tq-text-muted) !important; }

/* secondary and tertiary buttons */
[data-testid^="stBaseButton-secondary"] { background: var(--tq-surface-1) !important; color: var(--tq-text) !important;
  border-color: var(--tq-border-strong) !important; box-shadow: var(--tq-shadow); }
[data-testid^="stBaseButton-secondary"]:hover:not(:disabled) { border-color: var(--tq-accent) !important; color: var(--tq-accent) !important; }
[data-testid^="stBaseButton-tertiary"] { color: var(--tq-text) !important; }

/* help tooltips */
[data-testid="stTooltipContent"] { background-color: var(--tq-surface-1) !important; color: var(--tq-text) !important;
  border: 1px solid var(--tq-border) !important; box-shadow: var(--tq-shadow-pop) !important; }
[data-testid="stTooltipContent"] * { color: var(--tq-text) !important; }

/* tabs */
[data-testid="stTab"], [data-testid="stTab"] p { color: var(--tq-text-muted) !important; background: transparent !important; }
[data-testid="stTab"][aria-selected="true"], [data-testid="stTab"][aria-selected="true"] p { color: var(--tq-text) !important; }
[role="tablist"] { border-bottom-color: var(--tq-border) !important; box-shadow: inset 0 -1px 0 var(--tq-border); }
[role="tablist"]::after { background-color: var(--tq-border) !important; }

/* expanders and bordered containers */
[data-testid="stExpander"] details { background: var(--tq-surface-1) !important; border-color: var(--tq-border) !important;
  box-shadow: var(--tq-shadow); }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: var(--tq-text) !important; }
[data-testid="stExpander"] summary:hover { background: var(--tq-surface-2) !important; }
[data-testid="stVerticalBlock"] { border-color: var(--tq-border) !important; }

/* alerts: tinted surface, status-coloured text */
[data-testid="stAlertContainer"] { border: 1px solid var(--tq-border); }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {
  background: color-mix(in srgb, var(--tq-neutral) var(--tq-tint), var(--tq-surface-1)) !important; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {
  background: color-mix(in srgb, var(--tq-ok) var(--tq-tint), var(--tq-surface-1)) !important; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {
  background: color-mix(in srgb, var(--tq-warn) var(--tq-tint), var(--tq-surface-1)) !important; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {
  background: color-mix(in srgb, var(--tq-bad) var(--tq-tint), var(--tq-surface-1)) !important; }
[data-testid="stAlertContentInfo"], [data-testid="stAlertContentInfo"] * { color: var(--tq-text) !important; }
[data-testid="stAlertContentSuccess"], [data-testid="stAlertContentSuccess"] * { color: var(--tq-ok) !important; }
[data-testid="stAlertContentWarning"], [data-testid="stAlertContentWarning"] * { color: var(--tq-warn) !important; }
[data-testid="stAlertContentError"], [data-testid="stAlertContentError"] * { color: var(--tq-bad) !important; }

/* metrics, code, json, progress */
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * { color: var(--tq-text-muted) !important; }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * { color: var(--tq-text) !important; }
[data-testid="stCode"] pre, [data-testid="stCode"] code { background: var(--tq-surface-2) !important; color: var(--tq-text) !important; }
[data-testid="stJson"] { background: var(--tq-surface-2) !important; }

/* canvas-drawn dataframes: approximate a light table (the dataframe element only, never images) */
[data-testid="stDataFrame"] { filter: invert(1) hue-rotate(180deg); }
"""


# Inter / Inter Tight / JetBrains Mono from Google Fonts (falls back to system fonts when blocked)
FONTS = ('@import url("https://fonts.googleapis.com/css2?family=Inter:wght@400;450;500;600;650;700'
         '&family=Inter+Tight:wght@500;600;650&family=JetBrains+Mono:wght@400;600&display=swap");')


def build_css(theme: str) -> str:
    tokens = TOKENS.get(theme, TOKENS["dark"])
    root = ":root{" + "".join(f"--tq-{k}:{v};" for k, v in tokens.items()) + f"color-scheme:{theme};}}"
    css = FONTS + root + BASE_CSS + (LIGHT_CSS if theme == "light" else "")
    # The browser-side HTML sanitiser drops a whole <style> element whose text contains "<" followed by
    # a letter or "/" (for example in a comment), which would silently remove every rule. CSS selectors
    # never need "<", so it is removed defensively.
    return css.replace("<", "")


def inject_css(theme: str | None = None) -> None:
    """Emit the stylesheet. Style-only ``st.html`` goes to the event container (no layout space and
    not a markdown element, so it never mixes with the text the tests read)."""
    st.html("<style>" + build_css(theme or get_theme()) + "</style>")
