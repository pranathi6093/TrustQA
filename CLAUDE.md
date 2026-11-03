# TrustQA V1 — instructions for Claude

## Start of every session
- Read `PROJECT_STATE.md` completely before doing anything. It is the source of
  truth for phase status, decisions (D-xx), known issues and next steps.

## Hard rules
- Never modify, move or delete anything in `archive/` or `trustqa_phase*/`.
  They are the untouched original phase deliveries (gitignored).
- Never change dependencies (`requirements.txt`, `pyproject.toml`,
  `requirements-lock.proposed.txt`, packages in `.venv`) or source code
  (`src/`, `tests/`, `scripts/`, `configs/`) without explicit approval.
- Never claim a result you did not run in this session. Report actual commands
  and actual output, including failures and skips.
- Do not start a new phase without explicit approval.
- Never read, print or commit `.env`. It holds the LLM API key. Use
  `.env.example` to see which variables exist.
- Do not commit or push to Git unless explicitly asked.

## Environment
- Always use the project venv: `.venv\Scripts\python.exe` (Python 3.12.10).
  Do not use the system `python` (3.11) or `py` (3.13).
- Tesseract 5.4.0 is on the user PATH (`C:\Program Files\Tesseract-OCR`).
- Offline unit tests (no model downloads):
  set `HF_HUB_OFFLINE=1`, then
  `.venv\Scripts\python.exe -m pytest -m "not integration"`

## Recording results
- When results are verified (tests, scripts, model checks), record them in
  `PROJECT_STATE.md`: date, machine/OS, Python and Tesseract versions,
  exact command, and exact pass/fail/skip counts.
