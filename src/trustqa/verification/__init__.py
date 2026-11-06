"""Independent evidence verification (Phase 6). No LLM is called anywhere in this package.

Modules:
  nli_verifier            NLI model (labels from config.id2label), truncation-aware batched assessment
  numerical_validator     deterministic numbers: structured table operands, units, periods, arithmetic
  citation_validator      citation ground truth against stored document/page records
  contradiction_detector  cross-document contradictions and resolved (period/unit) conflicts
  confidence_calibrator   UNCALIBRATED heuristic scores (Phase 8 calibrates); FinalAnswer.confidence stays None
  answer_verifier         AnswerVerifier, verify_answer (spec §10), ask_trustqa (retrieve -> generate -> verify)
"""

from trustqa.verification.answer_verifier import (
    AnswerVerifier,
    VerificationReport,
    ask_trustqa,
    ask_trustqa_report,
    verify_answer,
    verify_answer_report,
)

__all__ = ["AnswerVerifier", "VerificationReport", "ask_trustqa", "ask_trustqa_report", "verify_answer",
           "verify_answer_report"]
