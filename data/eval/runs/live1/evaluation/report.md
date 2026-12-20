# TrustQA evaluation report — run `live1`

## Setup

- Questions in gold file: 50; gold SHA-256 at run `ae3c729292634c70…`
- Git commit `b40c430751255a81b30c9c9a59697d7eef03176f`
- Python 3.12.16, Linux-7.0.0-1024-azure-x86_64-with-glibc2.43, Tesseract 5.5.0
- Ground truth: human annotation (primary, single annotator); no LLM-as-judge is used; automatic proxies are labelled.
- **AUTOMATIC PROXY: answer correctness = numeric match for numeric gold, else exact match or token F1 >= 0.5; any answer to an unanswerable/false-premise/contradictory question is incorrect. It is not a human judgement of the system's answer.**
- Limitation: pilot of 50 questions on the user's documents: report sample sizes; results do not support broad generalisation.
- Answer types in the gold: {'answerable': 40, 'contradictory': 4, 'false_premise': 3, 'unanswerable': 3}
- Scores are `uncalibrated-heuristic-v1` (not probabilities); thresholds are initial, uncalibrated values.
- 95% intervals: percentile bootstrap over questions (2,000 resamples, seed 42). With ~50 questions they are wide; differences inside them are not evidence of an effect.

## Annotation

- Annotators: 1 (AI-drafted; verified by Deepti (single pass, no second annotator), AI-drafted; verified by Dhanishka (single pass, no second annotator), AI-drafted; verified by Keerthi (single pass, no second annotator), AI-drafted; verified by Pranathi (single pass, no second annotator)). Agreement: only one annotator: inter-annotator agreement cannot be measured and disagreements cannot be adjudicated; every gold label is a single person's judgement

- Post-run claim judgements for this run: 0 (fallback labels; gold expected_claims are matched by an automatic alignment)

## Variant `live_demo`

kind `full`, workspace `pymupdf`; outputs 50/50, ok 50, errors 0 ; observed models {'ollama_version': ['https://api.groq.com/openai/v1'], 'reranker_revision': ['233902d25c440f23af6f7d6e94d2946bac0bee0a'], 'embedder_revision': ['5c38ec7c405ec4b44b94cc5a9bb96e735b38267a'], 'nli_revision': ['6f5cf0a2b59cabb106aca4c287eed12e357e90eb']}

#### Retrieval (page-level relevance)

| Metric | Value [95% CI] (n) |
| --- | --- |
| recall@1 | 0.562 [0.425, 0.692] (n=40) |
| precision@1 | 0.675 [0.525, 0.825] (n=40) |
| ndcg@1 | 0.675 [0.525, 0.825] (n=40) |
| recall@3 | 0.742 [0.617, 0.850] (n=40) |
| precision@3 | 0.392 [0.317, 0.458] (n=40) |
| ndcg@3 | 0.698 [0.582, 0.799] (n=40) |
| recall@5 | 0.775 [0.662, 0.871] (n=40) |
| precision@5 | 0.300 [0.245, 0.355] (n=40) |
| ndcg@5 | 0.712 [0.603, 0.805] (n=40) |
| mrr | 0.764 [0.643, 0.868] (n=40) |

#### Answer quality

| Metric | Value [95% CI] (n) |
| --- | --- |
| exact_match | 0.000 [0.000, 0.000] (n=40) |
| token_f1 | 0.225 [0.148, 0.306] (n=40) |
| exact_match_generated | 0.000 [0.000, 0.000] (n=40) |
| token_f1_generated | 0.300 [0.231, 0.372] (n=40) |
| numerical_accuracy | 0.458 [0.250, 0.667] (n=24) |
| numerical_operand_recall | not computable (no numeric gold with operands has an answer) |
| numerical_accuracy_grounded | not computable (no numeric gold with operands has an answer) |

_delivered answer = empty when the system abstained; *_generated = the LLM text; numerical accuracy = the gold expected result within its tolerance_

#### Evidence and citations

| Metric | Value [95% CI] (n) |
| --- | --- |
| claim_support_rate_system | 0.531 (n=64) |
| unsupported_claim_rate_system | 0.150 (n=40) |
| unsupported_claim_rate_human | 0.000 (n=23) |
| citation_precision | 0.718 [0.564, 0.846] (n=39) |
| citation_recall | 0.778 [0.604, 0.917] (n=24) |
| citation_document_correctness | 1.000 [1.000, 1.000] (n=39) |
| citation_page_correctness | 0.718 [0.564, 0.846] (n=39) |
| citation_region_correctness | not computable (no gold evidence bbox matched a correct-page citation with a bbox) |
| citation_validation_vs_gold | 0.538 (n=73); precision 0.560; recall 0.519; f1 0.538 |

#### Verification

| Metric | Value [95% CI] (n) |
| --- | --- |
| claim_classification | 0.700 (n=30); macro_f1 0.824 |
| expected_claim_recall | 0.522 [0.377, 0.671] (n=38) |
| conflict_interpretation_accuracy | 0.500 [0.000, 1.000] (n=4) |
| conflict_interpretation_accuracy_fine | 0.500 [0.000, 1.000] (n=4) |
| conflict_source_recall | 0.375 [0.000, 0.750] (n=4) |
| contradiction_detection | 0.571 (n=50); precision 0.667; recall 0.500; f1 0.571 |
| conflict_any_detection | 0.444 (n=50); precision 0.400; recall 0.500; f1 0.444 |

#### Abstention and calibration

| Metric | Value [95% CI] (n) |
| --- | --- |
| abstention_accuracy | 0.660 [0.540, 0.780] (n=50) |
| coverage | 0.500 [0.360, 0.640] (n=50) |
| selective_accuracy | 0.720 [0.559, 0.880] (n=25) |
| ece_uncalibrated_score | 0.224 (n=39) |
| brier_uncalibrated_score | 0.246 (n=39) |
| calibration_cv_isotonic | not computable (cross-validated isotonic calibration (1-fold document-grouped, out-of-fold predictions, seed 42): fewer than 2 document groups) |
| calibration_cv_platt | not computable (cross-validated platt calibration (1-fold document-grouped, out-of-fold predictions, seed 42): fewer than 2 document groups) |
| correctness_rule | AUTOMATIC PROXY: answer correctness = numeric match for numeric gold, else exact match or token F1 >= 0.5; any answer to an unanswerable/false-premise/contradictory question is incorrect. It is not a human judgement of the system's answer. |

_Correctness rule: AUTOMATIC PROXY: answer correctness = numeric match for numeric gold, else exact match or token F1 >= 0.5; any answer to an unanswerable/false-premise/contradictory question is incorrect. It is not a human judgement of the system's answer._

#### Performance (seconds per question)

| Metric | Value [95% CI] (n) |
| --- | --- |
| retrieval | 1.696 (n=50); median_s 1.649; p90_s 1.772 |
| generation | 12.517 (n=50); median_s 12.163; p90_s 19.494 |
| verification | 5.347 (n=50); median_s 4.742; p90_s 10.404 |
| generation_uncached | 12.517 (n=50); median_s 12.163; p90_s 19.494 |
| total | 19.560 (n=50); median_s 20.078; p90_s 26.546 |
| input_tokens | 2981.680 [2894.539, 3074.956] (n=50) |
| output_tokens | 221.120 [197.919, 246.144] (n=50) |
| llm_calls_total | 50 |
| llm_cache_hits_total | 0 |
| api_cost | not computable (not computable: the D-01 LLM runs locally in Ollama; there is no per-token price. Token counts are reported instead) |

#### By answer type: answerable

| Metric | Value [95% CI] (n) |
| --- | --- |
| exact_match | 0.000 [0.000, 0.000] (n=40) |
| token_f1 | 0.225 [0.148, 0.306] (n=40) |
| numeric_correct | 0.458 [0.250, 0.667] (n=24) |
| abstention_correct | 0.600 [0.450, 0.750] (n=40) |
| recall@5 | 0.775 [0.662, 0.871] (n=40) |

#### By answer type: contradictory

| Metric | Value [95% CI] (n) |
| --- | --- |
| abstention_correct | 1.000 [1.000, 1.000] (n=4) |

#### By answer type: unanswerable

| Metric | Value [95% CI] (n) |
| --- | --- |
| abstention_correct | 1.000 [1.000, 1.000] (n=3) |

#### By answer type: false_premise

| Metric | Value [95% CI] (n) |
| --- | --- |
| abstention_correct | 0.667 [0.000, 1.000] (n=3) |

#### By tag: team:single_document

| Metric | Value [95% CI] (n) |
| --- | --- |
| exact_match | 0.000 [0.000, 0.000] (n=10) |
| token_f1 | 0.363 [0.170, 0.560] (n=10) |
| numeric_correct | 1.000 [1.000, 1.000] (n=4) |
| abstention_correct | 0.800 [0.500, 1.000] (n=10) |
| recall@5 | 0.900 [0.700, 1.000] (n=10) |

#### By tag: team:numerical_table

| Metric | Value [95% CI] (n) |
| --- | --- |
| exact_match | 0.000 [0.000, 0.000] (n=10) |
| token_f1 | 0.153 [0.067, 0.244] (n=10) |
| numeric_correct | 0.500 [0.200, 0.800] (n=10) |
| abstention_correct | 0.600 [0.300, 0.900] (n=10) |
| recall@5 | 0.800 [0.500, 1.000] (n=10) |

#### By tag: team:multi_document

| Metric | Value [95% CI] (n) |
| --- | --- |
| exact_match | 0.000 [0.000, 0.000] (n=10) |
| token_f1 | 0.280 [0.104, 0.472] (n=10) |
| abstention_correct | 0.500 [0.200, 0.800] (n=10) |
| recall@5 | 0.450 [0.333, 0.550] (n=10) |

#### By tag: team:multi_hop

| Metric | Value [95% CI] (n) |
| --- | --- |
| exact_match | 0.000 [0.000, 0.000] (n=10) |
| token_f1 | 0.106 [0.035, 0.183] (n=10) |
| numeric_correct | 0.200 [0.000, 0.500] (n=10) |
| abstention_correct | 0.500 [0.200, 0.800] (n=10) |
| recall@5 | 0.950 [0.850, 1.000] (n=10) |

#### By tag: team:unanswerable_tricky

| Metric | Value [95% CI] (n) |
| --- | --- |
| abstention_correct | 0.900 [0.700, 1.000] (n=10) |

#### By category: digital_factual

| Metric | Value [95% CI] (n) |
| --- | --- |
| exact_match | 0.000 [0.000, 0.000] (n=10) |
| token_f1 | 0.363 [0.170, 0.560] (n=10) |
| numeric_correct | 1.000 [1.000, 1.000] (n=4) |
| abstention_correct | 0.800 [0.500, 1.000] (n=10) |
| recall@5 | 0.900 [0.700, 1.000] (n=10) |

#### By category: table_numerical

| Metric | Value [95% CI] (n) |
| --- | --- |
| exact_match | 0.000 [0.000, 0.000] (n=10) |
| token_f1 | 0.153 [0.067, 0.244] (n=10) |
| numeric_correct | 0.500 [0.200, 0.800] (n=10) |
| abstention_correct | 0.600 [0.300, 0.900] (n=10) |
| recall@5 | 0.800 [0.500, 1.000] (n=10) |

#### By category: multi_document

| Metric | Value [95% CI] (n) |
| --- | --- |
| exact_match | 0.000 [0.000, 0.000] (n=10) |
| token_f1 | 0.280 [0.104, 0.472] (n=10) |
| abstention_correct | 0.500 [0.200, 0.800] (n=10) |
| recall@5 | 0.450 [0.333, 0.550] (n=10) |

#### By category: other

| Metric | Value [95% CI] (n) |
| --- | --- |
| exact_match | 0.000 [0.000, 0.000] (n=10) |
| token_f1 | 0.106 [0.035, 0.183] (n=10) |
| numeric_correct | 0.200 [0.000, 0.500] (n=10) |
| abstention_correct | 0.500 [0.200, 0.800] (n=10) |
| recall@5 | 0.950 [0.850, 1.000] (n=10) |

#### By category: conflicting

| Metric | Value [95% CI] (n) |
| --- | --- |
| abstention_correct | 1.000 [1.000, 1.000] (n=4) |

#### By category: insufficient_evidence

| Metric | Value [95% CI] (n) |
| --- | --- |
| abstention_correct | 0.833 [0.500, 1.000] (n=6) |

## Variant `live_demo_no_verification`

kind `derived`, workspace `pymupdf`; outputs 50/50, ok 50, errors 0 ; observed models {}

#### Retrieval (page-level relevance)

| Metric | Value [95% CI] (n) |
| --- | --- |
| recall@1 | 0.562 [0.425, 0.692] (n=40) |
| precision@1 | 0.675 [0.525, 0.825] (n=40) |
| ndcg@1 | 0.675 [0.525, 0.825] (n=40) |
| recall@3 | 0.742 [0.617, 0.850] (n=40) |
| precision@3 | 0.392 [0.317, 0.458] (n=40) |
| ndcg@3 | 0.698 [0.582, 0.799] (n=40) |
| recall@5 | 0.775 [0.662, 0.871] (n=40) |
| precision@5 | 0.300 [0.245, 0.355] (n=40) |
| ndcg@5 | 0.712 [0.603, 0.805] (n=40) |
| mrr | 0.764 [0.643, 0.868] (n=40) |

#### Answer quality

| Metric | Value [95% CI] (n) |
| --- | --- |
| exact_match | 0.000 [0.000, 0.000] (n=40) |
| token_f1 | 0.281 [0.212, 0.355] (n=40) |
| exact_match_generated | 0.000 [0.000, 0.000] (n=40) |
| token_f1_generated | 0.300 [0.231, 0.372] (n=40) |
| numerical_accuracy | 0.583 [0.375, 0.792] (n=24) |
| numerical_operand_recall | not computable (no numeric gold with operands has an answer) |
| numerical_accuracy_grounded | not computable (no numeric gold with operands has an answer) |

_delivered answer = empty when the system abstained; *_generated = the LLM text; numerical accuracy = the gold expected result within its tolerance_

#### Evidence and citations

| Metric | Value [95% CI] (n) |
| --- | --- |
| claim_support_rate_system | not computable (no verified claims (variant without verification or no claims)) |
| unsupported_claim_rate_system | not computable (no verified claims in delivered answers) |
| unsupported_claim_rate_human | 0.000 (n=30) |
| citation_precision | 0.630 [0.521, 0.740] (n=73) |
| citation_recall | 0.716 [0.578, 0.838] (n=34) |
| citation_document_correctness | 0.986 [0.959, 1.000] (n=73) |
| citation_page_correctness | 0.639 [0.528, 0.750] (n=72) |
| citation_region_correctness | not computable (no gold evidence bbox matched a correct-page citation with a bbox) |

#### Verification

| Metric | Value [95% CI] (n) |
| --- | --- |
| claim_classification | not computable (no verified system claim has a gold label (no expected_claims matched and no claim judgement)) |
| expected_claim_recall | 0.522 [0.377, 0.671] (n=38) |
| conflict_interpretation_accuracy | 0.500 [0.000, 1.000] (n=4) |
| conflict_interpretation_accuracy_fine | 0.500 [0.000, 1.000] (n=4) |
| conflict_source_recall | 0.375 [0.000, 0.750] (n=4) |
| contradiction_detection | 0.667 (n=50); precision 1.000; recall 0.500; f1 0.667 |
| conflict_any_detection | 0.667 (n=50); precision 1.000; recall 0.500; f1 0.667 |

#### Abstention and calibration

| Metric | Value [95% CI] (n) |
| --- | --- |
| abstention_accuracy | 0.780 [0.660, 0.880] (n=50) |
| coverage | 0.780 [0.660, 0.880] (n=50) |
| selective_accuracy | 0.538 [0.385, 0.692] (n=39) |
| ece_uncalibrated_score | not computable (no verified answer with claims and a score (basic RAG / no verification have no score)) |
| brier_uncalibrated_score | not computable (no verified answer with claims and a score (basic RAG / no verification have no score)) |
| correctness_rule | AUTOMATIC PROXY: answer correctness = numeric match for numeric gold, else exact match or token F1 >= 0.5; any answer to an unanswerable/false-premise/contradictory question is incorrect. It is not a human judgement of the system's answer. |

_Correctness rule: AUTOMATIC PROXY: answer correctness = numeric match for numeric gold, else exact match or token F1 >= 0.5; any answer to an unanswerable/false-premise/contradictory question is incorrect. It is not a human judgement of the system's answer._

#### Performance (seconds per question)

| Metric | Value [95% CI] (n) |
| --- | --- |
| retrieval | 1.696 (n=50); median_s 1.649; p90_s 1.772 |
| generation | 12.517 (n=50); median_s 12.163; p90_s 19.494 |
| verification | 5.347 (n=50); median_s 4.742; p90_s 10.404 |
| generation_uncached | 12.517 (n=50); median_s 12.163; p90_s 19.494 |
| total | 19.560 (n=50); median_s 20.078; p90_s 26.546 |
| input_tokens | 2981.680 [2894.539, 3074.956] (n=50) |
| output_tokens | 221.120 [197.919, 246.144] (n=50) |
| llm_calls_total | 50 |
| llm_cache_hits_total | 0 |
| api_cost | not computable (not computable: the D-01 LLM runs locally in Ollama; there is no per-token price. Token counts are reported instead) |

#### By answer type: answerable

| Metric | Value [95% CI] (n) |
| --- | --- |
| exact_match | 0.000 [0.000, 0.000] (n=40) |
| token_f1 | 0.281 [0.212, 0.355] (n=40) |
| numeric_correct | 0.583 [0.375, 0.792] (n=24) |
| abstention_correct | 0.850 [0.725, 0.950] (n=40) |
| recall@5 | 0.775 [0.662, 0.871] (n=40) |

#### By answer type: contradictory

| Metric | Value [95% CI] (n) |
| --- | --- |
| abstention_correct | 0.000 [0.000, 0.000] (n=4) |

#### By answer type: unanswerable

| Metric | Value [95% CI] (n) |
| --- | --- |
| abstention_correct | 1.000 [1.000, 1.000] (n=3) |

#### By answer type: false_premise

| Metric | Value [95% CI] (n) |
| --- | --- |
| abstention_correct | 0.667 [0.000, 1.000] (n=3) |

#### By tag: team:single_document

| Metric | Value [95% CI] (n) |
| --- | --- |
| exact_match | 0.000 [0.000, 0.000] (n=10) |
| token_f1 | 0.439 [0.286, 0.593] (n=10) |
| numeric_correct | 1.000 [1.000, 1.000] (n=4) |
| abstention_correct | 1.000 [1.000, 1.000] (n=10) |
| recall@5 | 0.900 [0.700, 1.000] (n=10) |

#### By tag: team:numerical_table

| Metric | Value [95% CI] (n) |
| --- | --- |
| exact_match | 0.000 [0.000, 0.000] (n=10) |
| token_f1 | 0.186 [0.100, 0.273] (n=10) |
| numeric_correct | 0.600 [0.300, 0.900] (n=10) |
| abstention_correct | 0.900 [0.700, 1.000] (n=10) |
| recall@5 | 0.800 [0.500, 1.000] (n=10) |

#### By tag: team:multi_document

| Metric | Value [95% CI] (n) |
| --- | --- |
| exact_match | 0.000 [0.000, 0.000] (n=10) |
| token_f1 | 0.345 [0.184, 0.507] (n=10) |
| abstention_correct | 0.700 [0.400, 1.000] (n=10) |
| recall@5 | 0.450 [0.333, 0.550] (n=10) |

#### By tag: team:multi_hop

| Metric | Value [95% CI] (n) |
| --- | --- |
| exact_match | 0.000 [0.000, 0.000] (n=10) |
| token_f1 | 0.154 [0.092, 0.217] (n=10) |
| numeric_correct | 0.400 [0.100, 0.700] (n=10) |
| abstention_correct | 0.800 [0.500, 1.000] (n=10) |
| recall@5 | 0.950 [0.850, 1.000] (n=10) |

#### By tag: team:unanswerable_tricky

| Metric | Value [95% CI] (n) |
| --- | --- |
| abstention_correct | 0.500 [0.200, 0.800] (n=10) |

#### By category: digital_factual

| Metric | Value [95% CI] (n) |
| --- | --- |
| exact_match | 0.000 [0.000, 0.000] (n=10) |
| token_f1 | 0.439 [0.286, 0.593] (n=10) |
| numeric_correct | 1.000 [1.000, 1.000] (n=4) |
| abstention_correct | 1.000 [1.000, 1.000] (n=10) |
| recall@5 | 0.900 [0.700, 1.000] (n=10) |

#### By category: table_numerical

| Metric | Value [95% CI] (n) |
| --- | --- |
| exact_match | 0.000 [0.000, 0.000] (n=10) |
| token_f1 | 0.186 [0.100, 0.273] (n=10) |
| numeric_correct | 0.600 [0.300, 0.900] (n=10) |
| abstention_correct | 0.900 [0.700, 1.000] (n=10) |
| recall@5 | 0.800 [0.500, 1.000] (n=10) |

#### By category: multi_document

| Metric | Value [95% CI] (n) |
| --- | --- |
| exact_match | 0.000 [0.000, 0.000] (n=10) |
| token_f1 | 0.345 [0.184, 0.507] (n=10) |
| abstention_correct | 0.700 [0.400, 1.000] (n=10) |
| recall@5 | 0.450 [0.333, 0.550] (n=10) |

#### By category: other

| Metric | Value [95% CI] (n) |
| --- | --- |
| exact_match | 0.000 [0.000, 0.000] (n=10) |
| token_f1 | 0.154 [0.092, 0.217] (n=10) |
| numeric_correct | 0.400 [0.100, 0.700] (n=10) |
| abstention_correct | 0.800 [0.500, 1.000] (n=10) |
| recall@5 | 0.950 [0.850, 1.000] (n=10) |

#### By category: conflicting

| Metric | Value [95% CI] (n) |
| --- | --- |
| abstention_correct | 0.000 [0.000, 0.000] (n=4) |

#### By category: insufficient_evidence

| Metric | Value [95% CI] (n) |
| --- | --- |
| abstention_correct | 0.833 [0.500, 1.000] (n=6) |

## Ablations (paired, reference minus other)

### 1. Basic RAG vs complete TrustQA

**Changes:** basic_rag changes FIVE components at once: (1) retrieval = dense only (no BM25, no RRF fusion, no cross-encoder reranking), same final evidence count 5 and same context budget; (2) prompt = plain 'baseline-rag-v1' (no evidence aliases, no extraction-quality notes, no claim/citation/conflict fields), one LLM call; (3) no claims or citations; (4) no verification (no NLI, numbers, citation validation, contradiction checks); (5) abstention only when the model writes INSUFFICIENT_EVIDENCE. Same corpus/workspace, questions, LLM, digest and decoding settings. Differences cannot be attributed to one component; ablations 3, 4 and 6 separate them. Held fixed: corpus, questions, gold, evaluation protocol, chunking (300/800/80 parents, 448-token children), embedding/reranker/NLI models, the D-01 LLM with its digest and decoding settings.

not computable: variants not run: ['basic_rag', 'trustqa_full']

### 2. Basic parsing vs layout-aware extraction

**Changes:** Changes only the parser (PyMuPDF baseline instead of Docling; Tesseract where needed), hence the extraction, chunks and index. Held fixed: corpus, questions, gold, evaluation protocol, chunking (300/800/80 parents, 448-token children), embedding/reranker/NLI models, the D-01 LLM with its digest and decoding settings.

not computable: variants not run: ['parsing_basic', 'trustqa_full']

### 3. Dense vs BM25 vs hybrid retrieval

**Changes:** Changes only which first-stage retrievers run (dense only / BM25 only / both + RRF); the reranker and everything downstream are unchanged. Held fixed: corpus, questions, gold, evaluation protocol, chunking (300/800/80 parents, 448-token children), embedding/reranker/NLI models, the D-01 LLM with its digest and decoding settings.

not computable: variants not run: ['retrieval_bm25', 'retrieval_dense', 'trustqa_full']

### 4. No reranking vs reranking

**Changes:** Changes only the reranker (off: the first 5 RRF results are kept). Held fixed: corpus, questions, gold, evaluation protocol, chunking (300/800/80 parents, 448-token children), embedding/reranker/NLI models, the D-01 LLM with its digest and decoding settings.

not computable: variants not run: ['retrieval_no_rerank', 'trustqa_full']

### 5. Flattened vs structured tables

**Changes:** Changes only the table representation: tables linearised to plain text (no cells, headers, units or parsed values), re-chunked and re-indexed; same Docling extraction otherwise. Held fixed: corpus, questions, gold, evaluation protocol, chunking (300/800/80 parents, 448-token children), embedding/reranker/NLI models, the D-01 LLM with its digest and decoding settings.

not computable: variants not run: ['tables_flattened', 'trustqa_full']

### 6. No verification vs NLI verification

**Changes:** Same saved evidence and generated answers; changes only whether NLI verification (without numbers) runs; without it the generator's answer, citations and own abstention are delivered as is. Held fixed: corpus, questions, gold, evaluation protocol, chunking (300/800/80 parents, 448-token children), embedding/reranker/NLI models, the D-01 LLM with its digest and decoding settings.

not computable: variants not run: ['no_verification', 'verify_nli_only']

### 7. NLI vs NLI + numerical verification

**Changes:** Same saved evidence and generated answers; changes only whether the deterministic numerical validator runs (off: numerical claims are judged by NLI). Held fixed: corpus, questions, gold, evaluation protocol, chunking (300/800/80 parents, 448-token children), embedding/reranker/NLI models, the D-01 LLM with its digest and decoding settings.

not computable: variants not run: ['trustqa_full', 'verify_nli_only']

### 8. Generated citations vs ground-truth citation validation

**Changes:** Same outputs; changes only whether citations are filtered by validation against the stored pages. Held fixed: corpus, questions, gold, evaluation protocol, chunking (300/800/80 parents, 448-token children), embedding/reranker/NLI models, the D-01 LLM with its digest and decoding settings.

not computable: variants not run: ['citations_unvalidated', 'trustqa_full']

### 9. No abstention vs evidence-based abstention

**Changes:** Same outputs; changes only whether verification-based abstention withholds the answer. Held fixed: corpus, questions, gold, evaluation protocol, chunking (300/800/80 parents, 448-token children), embedding/reranker/NLI models, the D-01 LLM with its digest and decoding settings.

not computable: variants not run: ['no_abstention', 'trustqa_full']

### 10. Clean OCR vs degraded OCR

**Changes:** Changes only the input images of the selected documents (rasterised 110 dpi, blur, noise, JPEG) and therefore their OCR. Held fixed: corpus, questions, gold, evaluation protocol, chunking (300/800/80 parents, 448-token children), embedding/reranker/NLI models, the D-01 LLM with its digest and decoding settings.

not computable: variants not run: ['ocr_degraded', 'trustqa_full']

### 11. Consistent vs conflicting documents

**Changes:** Changes only the corpus: the manifest's conflicting_documents removed (consistent) vs present. Questions, models and settings are unchanged.

not computable: variants not run: ['corpus_consistent', 'trustqa_full']

### 101. Extra: quality_aware off vs on (Known issue 30)

**Changes:** Same saved outputs; changes only verification.quality_aware. Held fixed: corpus, questions, gold, evaluation protocol, chunking (300/800/80 parents, 448-token children), embedding/reranker/NLI models, the D-01 LLM with its digest and decoding settings.

not computable: variants not run: ['quality_aware_off', 'trustqa_full']

### 102. Extra: section path in the indexed text (D-25)

**Changes:** Changes only retrieval.index_section_path (the indexed text, hence the index). Held fixed: corpus, questions, gold, evaluation protocol, chunking (300/800/80 parents, 448-token children), embedding/reranker/NLI models, the D-01 LLM with its digest and decoding settings.

not computable: variants not run: ['index_section_path', 'trustqa_full']

## Document processing

#### Workspace `pymupdf`

| Metric | Value [95% CI] (n) |
| --- | --- |
| cer | not computable (no processing references supplied (references in the dataset manifest; Part V §4 manually checked)) |
| wer | not computable (no processing references supplied (references in the dataset manifest; Part V §4 manually checked)) |
| table_structure | not computable (no processing references supplied (references in the dataset manifest; Part V §4 manually checked)) |
| extraction_failure_detection | not computable (no processing references supplied (references in the dataset manifest; Part V §4 manually checked)) |

#### Workspace `pymupdf` ingestion timings

| Metric | Value [95% CI] (n) |
| --- | --- |
| validation | 0.012 (n=5); median_s 0.006; p90_s 0.022 |
| registration | 0.003 (n=5); median_s 0.003; p90_s 0.004 |
| classification | 1.679 (n=5); median_s 0.702; p90_s 3.793 |
| layout_extraction | 18.178 (n=5); median_s 8.083; p90_s 40.066 |
| ocr | 2.917 (n=5); median_s 1.282; p90_s 7.188 |
| tables | 0.000 (n=5); median_s 0.000; p90_s 0.000 |
| records | 0.082 (n=5); median_s 0.019; p90_s 0.204 |
| persist | 0.069 (n=5); median_s 0.021; p90_s 0.157 |
| document_wall | 22.973 (n=5); median_s 10.049; p90_s 50.315 |

