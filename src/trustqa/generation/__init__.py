"""Grounded answer generation and claim decomposition (Phase 5).

Modules:
  llm_client        OllamaClient (single provider, D-01), ResponseCache, LLMRequest/LLMResponse
  prompts           prompt v1, evidence rendering within the budget, output schemas, parsing
  claim_decomposer  draft claims -> ClaimRecord (citation, number and page checks)
  answer_generator  AnswerGenerator, GeneratedAnswer, generate_answer (spec §10)
"""

from trustqa.generation.answer_generator import AnswerGenerator, DraftStatus, GeneratedAnswer, generate_answer
from trustqa.generation.llm_client import (LLMRequest, LLMResponse, OllamaClient, OpenAICompatibleClient, ResponseCache,
                                          make_llm_client)

__all__ = ["AnswerGenerator", "DraftStatus", "GeneratedAnswer", "generate_answer", "LLMRequest", "LLMResponse",
           "OllamaClient", "OpenAICompatibleClient", "ResponseCache", "make_llm_client"]
