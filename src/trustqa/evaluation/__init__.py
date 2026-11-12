"""Phase 8: gold annotations, metrics, calibration, ablations, evaluation runner and demonstrations.

Modules:
  gold         gold question schema (JSONL), validator (filename + page -> doc_id), agreement report
  references   CER/WER transcriptions, table references, extraction-failure labels, claim judgements
  metrics      retrieval / answer / citation / verification / abstention / processing / latency metrics
  calibration  ECE, Brier, reliability bins, cross-validated isotonic / Platt (pilot, never written back)
  ablations    the 11 ablations as named variants + workspaces + runtime estimates + proposed schedule
  transforms   flattened tables, degraded PDFs, workspace document copies
  baseline     basic RAG baseline (same LLM, same retrieval budget, no verification)
  workspace    dataset manifest, per-workspace configuration and ingestion (resumable)
  runner       resumable, crash-safe per-question runner (script, not the API)
  views        uniform per-question view of raw outputs (and the derived no-verification/abstention views)
  evaluate     scoring of a run against gold + references; report (report.py)
  demos        the six mandatory demonstrations
"""
