# Phase 5 structured-output examples (real model output, prompt v2)

Produced on 2026-11-04 with **real output** from the D-01 model:

- **Model:** `qwen3:4b-instruct-2507-q4_K_M`, digest `0edcdef3…`, served by Ollama 0.40.14 on the target laptop (CPU only), prompt version `v2`, temperature 0, seed 42, `num_ctx` 8192, `num_predict` 2048.
- **Calls:** one live call per question, 3 in total. The raw responses are cached in `data/llm_cache/<model>/v2/`, which is git-ignored. The v1 entries are kept there too but are never reused.
- **Evidence:** retrieved from the 7 Docling-processed demo PDFs (`scripts/process_pdf.py --demo`, `scripts/build_index.py build`) with the real embedder and reranker; top 5 evidence per question.
- **Real values:** the token counts, durations and cache keys in `generation.extra_params.calls` are all real.

| File | Question | Tokens: prompt / output | Total s (load, prompt, generation) | Result |
| --- | --- | --- | --- | --- |
| `generated_answer.table_question.json` | What was the revenue of the North and South regions? | 1,106 / 260 | 71.4 (12.9, 24.9, 33.5) | `ANSWERED`, model said `answered`. Numbers kept verbatim (`1,234.5`, `(65)`). The OCR warning is now attributed to the right cell ("cell (2,2) raw='1O5'"). **Remaining defect:** the model writes "USD million" for the evidence's "USD m" in both claims and the answer. Code flags this three times as `UNIT_NOT_VERBATIM` and never corrects it; Phase 6 must treat it as a unit mismatch. `LOW_AVAILABLE_RAM` was raised. |
| `generated_answer.text_question.json` | How many stations did the field survey record? | 1,334 / 79 | 49.5 (8.7, 29.8, 10.9) | `ANSWERED`, model said `answered`; "forty two" kept as words in the answer and the claim; no flags. |
| `generated_answer.unanswerable.json` | What was the institute's net profit in 2025? | 1,148 / 112 | 47.3 (7.5, 25.8, 14.0) | `INSUFFICIENT_EVIDENCE`, model said `insufficient_evidence`; no claims; says what is missing; no flags. |
| `answer_request.v2.txt` | (table question) | | | The exact system prompt, user message (v2 `quality` attributes carry each warning's message) and JSON schema of the first call. |

Each call reloads the model (7–13 s), because it is unloaded after every answer (D-05).

`tests/unit/generation/test_examples.py` checks that these files still validate against the current models.
