# Answers in run live1

## Q01 (answerable, digital_factual)

**Q:** How many identical layers make up the Transformer's encoder stack?

**Gold:** 6 (N = 6)  
**Gold pages:** attention_2017.pdf p3

- **live_demo:** abstained=False, proxy_correct=True, conflicts=0, cites: attention_2017.pdf p3

  > The Transformer's encoder stack is composed of six identical layers.

- **live_demo_no_verification:** abstained=False, proxy_correct=True, conflicts=0, cites: attention_2017.pdf p2/3

  > The Transformer's encoder stack is composed of six identical layers.

## Q02 (answerable, digital_factual)

**Q:** How many parallel attention heads does the Transformer use?

**Gold:** 8 heads (h = 8)  
**Gold pages:** attention_2017.pdf p5

- **live_demo:** abstained=False, proxy_correct=True, conflicts=0, cites: attention_2017.pdf p5

  > The Transformer uses eight parallel attention heads.

- **live_demo_no_verification:** abstained=False, proxy_correct=True, conflicts=0, cites: attention_2017.pdf p5

  > The Transformer uses eight parallel attention heads.

## Q03 (answerable, digital_factual)

**Q:** What does the name BERT stand for?

**Gold:** Bidirectional Encoder Representations from Transformers  
**Gold pages:** bert_2018.pdf p1

- **live_demo:** abstained=False, proxy_correct=True, conflicts=0, cites: bert_2018.pdf p1

  > BERT stands for Bidirectional Encoder Representations from Transformers.

- **live_demo_no_verification:** abstained=False, proxy_correct=True, conflicts=0, cites: bert_2018.pdf p1

  > BERT stands for Bidirectional Encoder Representations from Transformers.

## Q04 (answerable, digital_factual)

**Q:** Which two attention mechanisms does Mistral 7B use?

**Gold:** Grouped-query attention (GQA) and sliding window attention (SWA)  
**Gold pages:** mistral_7b_2023.pdf p1

- **live_demo:** abstained=False, proxy_correct=True, conflicts=0, cites: mistral_7b_2023.pdf p1, mistral_7b_2023.pdf p1, mistral_7b_2023.pdf p1

  > Mistral 7B uses grouped-query attention (GQA) and sliding window attention (SWA).

- **live_demo_no_verification:** abstained=False, proxy_correct=True, conflicts=0, cites: mistral_7b_2023.pdf p1, mistral_7b_2023.pdf p1, mistral_7b_2023.pdf p1

  > Mistral 7B uses grouped-query attention (GQA) and sliding window attention (SWA).

## Q05 (answerable, digital_factual)

**Q:** Under which license is Mistral 7B released?

**Gold:** Apache 2.0  
**Gold pages:** mistral_7b_2023.pdf p1

- **live_demo:** abstained=False, proxy_correct=False, conflicts=0, cites: mistral_7b_2023.pdf p2, mistral_7b_2023.pdf p1

  > Mistral 7B is released under the Apache 2.0 license.

- **live_demo_no_verification:** abstained=False, proxy_correct=False, conflicts=0, cites: mistral_7b_2023.pdf p2, mistral_7b_2023.pdf p1

  > Mistral 7B is released under the Apache 2.0 license.

## Q06 (answerable, digital_factual)

**Q:** How many tokens of data was Llama 2 pretrained on?

**Gold:** 2 trillion tokens  
**Gold pages:** llama2_2023.pdf p5

- **live_demo:** abstained=False, proxy_correct=True, conflicts=0, cites: llama2_2023.pdf p77, llama2_2023.pdf p5

  > Llama 2 was pretrained on 2 trillion tokens of data.

- **live_demo_no_verification:** abstained=False, proxy_correct=True, conflicts=0, cites: llama2_2023.pdf p77, llama2_2023.pdf p5

  > Llama 2 was pretrained on 2 trillion tokens of data.

## Q07 (answerable, digital_factual)

**Q:** What new technique does the Llama 2 paper introduce to help control dialogue flow over multiple turns?

**Gold:** Ghost Attention (GAtt)  
**Gold pages:** llama2_2023.pdf p8

- **live_demo:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

- **live_demo_no_verification:** abstained=False, proxy_correct=False, conflicts=0, cites: llama2_2023.pdf p8/9, llama2_2023.pdf p16, llama2_2023.pdf p8/9, llama2_2023.pdf p16

  > The Llama 2 paper introduces a new technique called Ghost Attention (GAtt) to help control dialogue flow over multiple turns.

## Q08 (answerable, digital_factual)

**Q:** How many tokens were the Gemma 2B and 7B models trained on?

**Gold:** 3T tokens (2B) and 6T tokens (7B)  
**Gold pages:** gemma_2024.pdf p3

- **live_demo:** abstained=False, proxy_correct=True, conflicts=0, cites: gemma_2024.pdf p3, gemma_2024.pdf p3

  > Gemma 2B was trained on 3T tokens and Gemma 7B was trained on 6T tokens.

- **live_demo_no_verification:** abstained=False, proxy_correct=True, conflicts=0, cites: gemma_2024.pdf p3, gemma_2024.pdf p3

  > Gemma 2B was trained on 3T tokens and Gemma 7B was trained on 6T tokens.

## Q09 (answerable, digital_factual)

**Q:** What hardware was the Gemma 7B model trained on?

**Gold:** 4096 TPUv5e chips (16 pods)  
**Gold pages:** gemma_2024.pdf p3

- **live_demo:** abstained=False, proxy_correct=True, conflicts=0, cites: gemma_2024.pdf p3, gemma_2024.pdf p3, gemma_2024.pdf p3

  > The Gemma 7B model was trained on TPUv5e hardware, using pods of 256 chips arranged in a 16 × 16 2D torus, across 16 pods totaling 4096 TPUv5e.

- **live_demo_no_verification:** abstained=False, proxy_correct=True, conflicts=0, cites: gemma_2024.pdf p3, gemma_2024.pdf p3, gemma_2024.pdf p3

  > The Gemma 7B model was trained on TPUv5e hardware, using pods of 256 chips arranged in a 16 × 16 2D torus, across 16 pods totaling 4096 TPUv5e.

## Q10 (answerable, digital_factual)

**Q:** Which corpora was BERT pre-trained on?

**Gold:** BooksCorpus (800M words) and English Wikipedia (2,500M words)  
**Gold pages:** bert_2018.pdf p5

- **live_demo:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

- **live_demo_no_verification:** abstained=False, proxy_correct=False, conflicts=0, cites: bert_2018.pdf p14, bert_2018.pdf p14

  > BERT was pre‑trained on the BooksCorpus (800 M words) and Wikipedia (2,500 M words).

## Q11 (answerable, table_numerical)

**Q:** What BLEU score does Transformer (big) achieve on WMT 2014 English-to-German?

**Gold:** 28.4 BLEU  
**Gold pages:** attention_2017.pdf p8

- **live_demo:** abstained=False, proxy_correct=True, conflicts=0, cites: attention_2017.pdf p8

  > The Transformer (big) model achieves a BLEU score of 28.4 on the WMT 2014 English-to-German translation task.

- **live_demo_no_verification:** abstained=False, proxy_correct=True, conflicts=0, cites: attention_2017.pdf p8

  > The Transformer (big) model achieves a BLEU score of 28.4 on the WMT 2014 English-to-German translation task.

## Q12 (answerable, table_numerical)

**Q:** How many parameters does BERT-Large have?

**Gold:** 340M  
**Gold pages:** bert_2018.pdf p3

- **live_demo:** abstained=False, proxy_correct=True, conflicts=0, cites: bert_2018.pdf p3

  > BERT-Large has 340M parameters.

- **live_demo_no_verification:** abstained=False, proxy_correct=True, conflicts=0, cites: bert_2018.pdf p3

  > BERT-Large has 340M parameters.

## Q13 (answerable, table_numerical)

**Q:** What sliding window size does Mistral 7B use?

**Gold:** 4096  
**Gold pages:** mistral_7b_2023.pdf p2

- **live_demo:** abstained=False, proxy_correct=True, conflicts=0, cites: mistral_7b_2023.pdf p2

  > Mistral 7B uses a sliding window size of W = 4096.

- **live_demo_no_verification:** abstained=False, proxy_correct=True, conflicts=0, cites: mistral_7b_2023.pdf p2/3

  > Mistral 7B uses a sliding window size of W = 4096.

## Q14 (answerable, table_numerical)

**Q:** What GSM8K score does Mistral 7B get in the Mistral paper?

**Gold:** 52.20%  
**Gold pages:** mistral_7b_2023.pdf p4

- **live_demo:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

- **live_demo_no_verification:** abstained=False, proxy_correct=False, conflicts=0, cites: gemma_2024.pdf p7

  > Mistral 7B achieves a GSM8K score of 37.8 in the Mistral paper.

## Q15 (answerable, table_numerical)

**Q:** What MT Bench score does Mistral 7B Instruct achieve?

**Gold:** 6.84 +/- 0.07  
**Gold pages:** mistral_7b_2023.pdf p4

- **live_demo:** abstained=True, proxy_correct=, conflicts=1, cites: -

  > (no answer)

- **live_demo_no_verification:** abstained=False, proxy_correct=True, conflicts=0, cites: mistral_7b_2023.pdf p4/5

  > Mistral 7B Instruct achieves an MT Bench score of 6.84 +/- 0.07.

## Q16 (answerable, table_numerical)

**Q:** What were the total carbon emissions of pretraining the Llama 2 family?

**Gold:** 539.00 tCO2eq  
**Gold pages:** llama2_2023.pdf p7

- **live_demo:** abstained=False, proxy_correct=True, conflicts=0, cites: llama2_2023.pdf p7, llama2_2023.pdf p77

  > The total carbon emissions of pretraining the Llama 2 family were estimated to be 539 tCO2eq.

- **live_demo_no_verification:** abstained=False, proxy_correct=True, conflicts=0, cites: llama2_2023.pdf p7, llama2_2023.pdf p77

  > The total carbon emissions of pretraining the Llama 2 family were estimated to be 539 tCO2eq.

## Q17 (answerable, table_numerical)

**Q:** What MMLU score does Llama 2 70B achieve in the Llama 2 paper?

**Gold:** 68.9  
**Gold pages:** llama2_2023.pdf p8

- **live_demo:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

- **live_demo_no_verification:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

## Q18 (answerable, table_numerical)

**Q:** What context length do the Llama 2 models use?

**Gold:** 4k (4096 tokens)  
**Gold pages:** llama2_2023.pdf p6

- **live_demo:** abstained=False, proxy_correct=False, conflicts=0, cites: llama2_2023.pdf p47

  > The Llama 2 models use a context length of 4096 tokens.

- **live_demo_no_verification:** abstained=False, proxy_correct=False, conflicts=0, cites: llama2_2023.pdf p47

  > The Llama 2 models use a context length of 4096 tokens.

## Q19 (answerable, table_numerical)

**Q:** What MMLU score does the Gemma report give for Gemma 7B?

**Gold:** 64.3  
**Gold pages:** gemma_2024.pdf p6

- **live_demo:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

- **live_demo_no_verification:** abstained=False, proxy_correct=False, conflicts=0, cites: gemma_2024.pdf p7

  > The Gemma report gives a MMLU score of 64.6 for Gemma 7B.

## Q20 (answerable, table_numerical)

**Q:** What SQuAD v1.1 Test F1 did BERT reach?

**Gold:** 93.2  
**Gold pages:** bert_2018.pdf p1

- **live_demo:** abstained=False, proxy_correct=True, conflicts=0, cites: bert_2018.pdf p1

  > BERT reached a SQuAD v1.1 Test F1 of 93.2.

- **live_demo_no_verification:** abstained=False, proxy_correct=True, conflicts=0, cites: bert_2018.pdf p1

  > BERT reached a SQuAD v1.1 Test F1 of 93.2.

## Q21 (answerable, multi_document)

**Q:** Does Mistral 7B use grouped-query attention, and does Llama 2 7B?

**Gold:** Mistral 7B uses GQA; Llama 2 7B does not (only Llama 2 34B and 70B use GQA)  
**Gold pages:** mistral_7b_2023.pdf p1, llama2_2023.pdf p6

- **live_demo:** abstained=False, proxy_correct=True, conflicts=0, cites: mistral_7b_2023.pdf p1, mistral_7b_2023.pdf p1, llama2_2023.pdf p4

  > Both Mistral 7B and Llama 2 7B use grouped-query attention.

- **live_demo_no_verification:** abstained=False, proxy_correct=True, conflicts=0, cites: mistral_7b_2023.pdf p1, mistral_7b_2023.pdf p1, llama2_2023.pdf p4

  > Both Mistral 7B and Llama 2 7B use grouped-query attention.

## Q22 (answerable, multi_document)

**Q:** Which has the longer context length: Mistral 7B or Llama 2?

**Gold:** Mistral 7B: 8192 tokens vs Llama 2: 4k (4096)  
**Gold pages:** mistral_7b_2023.pdf p2, llama2_2023.pdf p6

- **live_demo:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

- **live_demo_no_verification:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

## Q23 (answerable, multi_document)

**Q:** Compare the vocabulary sizes of Mistral 7B and Gemma.

**Gold:** Mistral 7B: 32000; Gemma: 256128 (about 256k)  
**Gold pages:** mistral_7b_2023.pdf p2, gemma_2024.pdf p2

- **live_demo:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

- **live_demo_no_verification:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

## Q24 (answerable, multi_document)

**Q:** How do BERT-Base and the base Transformer compare in number of layers and attention heads?

**Gold:** BERT-Base: 12 layers, 12 heads; base Transformer: 6 layers (N = 6), 8 heads (h = 8)  
**Gold pages:** bert_2018.pdf p3, attention_2017.pdf p3, attention_2017.pdf p5

- **live_demo:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

- **live_demo_no_verification:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

## Q25 (answerable, multi_document)

**Q:** Which earlier paper's architecture do both Llama 2 and Gemma say they build on?

**Gold:** The Transformer (Vaswani et al., 2017), i.e. 'Attention Is All You Need'  
**Gold pages:** llama2_2023.pdf p5, gemma_2024.pdf p2, attention_2017.pdf p1

- **live_demo:** abstained=False, proxy_correct=False, conflicts=0, cites: gemma_2024.pdf p1

  > Both Llama 2 and Gemma state that they build on the transformer architecture introduced by Vaswani et al., 2017.

- **live_demo_no_verification:** abstained=False, proxy_correct=False, conflicts=0, cites: llama2_2023.pdf p5, gemma_2024.pdf p1

  > Both Llama 2 and Gemma state that they build on the transformer architecture introduced by Vaswani et al., 2017.

## Q26 (answerable, multi_document)

**Q:** What attention variants do Gemma 2B and Mistral 7B use instead of standard multi-head attention?

**Gold:** Gemma 2B: multi-query attention (num_kv_heads = 1); Mistral 7B: grouped-query attention (8 KV heads)  
**Gold pages:** gemma_2024.pdf p2, mistral_7b_2023.pdf p2

- **live_demo:** abstained=False, proxy_correct=True, conflicts=0, cites: gemma_2024.pdf p2, mistral_7b_2023.pdf p1

  > Gemma 2B uses multi-query attention, while Mistral 7B uses grouped-query attention.

- **live_demo_no_verification:** abstained=False, proxy_correct=True, conflicts=0, cites: gemma_2024.pdf p2, mistral_7b_2023.pdf p1

  > Gemma 2B uses multi-query attention, while Mistral 7B uses grouped-query attention.

## Q27 (answerable, multi_document)

**Q:** What β2 value do the Transformer paper and the Llama 2 paper use for their optimizers?

**Gold:** Transformer: β2 = 0.98 (Adam); Llama 2: β2 = 0.95 (AdamW)  
**Gold pages:** attention_2017.pdf p7, llama2_2023.pdf p5

- **live_demo:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

- **live_demo_no_verification:** abstained=False, proxy_correct=False, conflicts=0, cites: llama2_2023.pdf p5/6

  > The provided evidence states that the Llama 2 paper uses β2 = 0.95 for its optimizer, but it does not contain the β2 value used in the original Transformer paper.

## Q28 (answerable, multi_document)

**Q:** Does BERT or Llama 2 use bidirectional context, and which one is auto-regressive?

**Gold:** BERT uses bidirectional self-attention; Llama 2 is an auto-regressive (left-to-right) transformer  
**Gold pages:** bert_2018.pdf p3, llama2_2023.pdf p5

- **live_demo:** abstained=False, proxy_correct=True, conflicts=0, cites: bert_2018.pdf p2, bert_2018.pdf p1, llama2_2023.pdf p77

  > BERT uses bidirectional context, while Llama 2 is an auto‑regressive model.

- **live_demo_no_verification:** abstained=False, proxy_correct=True, conflicts=0, cites: bert_2018.pdf p1/2, bert_2018.pdf p1, llama2_2023.pdf p77

  > BERT uses bidirectional context, while Llama 2 is an auto‑regressive model.

## Q29 (answerable, multi_document)

**Q:** What hardware was used to train the Transformer, Llama 2 and Gemma?

**Gold:** Transformer: 8 NVIDIA P100 GPUs; Llama 2: NVIDIA A100 GPUs; Gemma: TPUv5e  
**Gold pages:** attention_2017.pdf p7, llama2_2023.pdf p6, gemma_2024.pdf p3

- **live_demo:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

- **live_demo_no_verification:** abstained=False, proxy_correct=False, conflicts=0, cites: llama2_2023.pdf p6

  > Llama 2 was pretrained on Meta’s Research Super Cluster and internal production clusters, both of which use NVIDIA A100 GPUs; the evidence does not provide information about the hardware used to train the Transformer model or Gemma.

## Q30 (answerable, multi_document)

**Q:** What positional encoding do the Transformer, Llama 2 and Gemma use?

**Gold:** Transformer: sinusoidal (sine and cosine); Llama 2 and Gemma: rotary positional embeddings (RoPE)  
**Gold pages:** attention_2017.pdf p6, llama2_2023.pdf p5, gemma_2024.pdf p2

- **live_demo:** abstained=False, proxy_correct=True, conflicts=0, cites: llama2_2023.pdf p5, gemma_2024.pdf p2

  > The Transformer models used in Llama 2 and Gemma both employ rotary positional embeddings (RoPE).

- **live_demo_no_verification:** abstained=False, proxy_correct=True, conflicts=0, cites: llama2_2023.pdf p5, gemma_2024.pdf p2

  > The Transformer models used in Llama 2 and Gemma both employ rotary positional embeddings (RoPE).

## Q31 (answerable, other)

**Q:** The Transformer (big) trained for 300,000 steps at 1.0 seconds per step. How many seconds is that, and is it consistent with the stated 3.5 days?

**Gold:** 300,000 s ≈ 3.47 days, consistent with 3.5 days  
**Gold pages:** attention_2017.pdf p7

- **live_demo:** abstained=False, proxy_correct=True, conflicts=0, cites: attention_2017.pdf p7

  > Training the Transformer (big) for 300,000 steps at 1.0 second per step equals 300,000 seconds, which is consistent with the reported training time of 3.5 days.

- **live_demo_no_verification:** abstained=False, proxy_correct=True, conflicts=0, cites: attention_2017.pdf p7/8, attention_2017.pdf p7/8, attention_2017.pdf p8, attention_2017.pdf p7/8, attention_2017.pdf p8

  > Training the Transformer (big) for 300,000 steps at 1.0 second per step equals 300,000 seconds, which is consistent with the reported training time of 3.5 days.

## Q32 (answerable, other)

**Q:** How large is BERT's total pre-training corpus in words, and does it match the corpus size stated later in the paper?

**Gold:** 3,300M words (800M + 2,500M), matching the '3.3 billion word corpus'  
**Gold pages:** bert_2018.pdf p5, bert_2018.pdf p13

- **live_demo:** abstained=False, proxy_correct=True, conflicts=0, cites: bert_2018.pdf p14

  > BERT’s total pre‑training corpus consists of 3,300M words (800M words from BooksCorpus plus 2,500M words from Wikipedia), and this total matches the corpus size later restated in the paper.

- **live_demo_no_verification:** abstained=False, proxy_correct=True, conflicts=0, cites: bert_2018.pdf p14, bert_2018.pdf p14, bert_2018.pdf p5

  > BERT’s total pre‑training corpus consists of 3,300M words (800M words from BooksCorpus plus 2,500M words from Wikipedia), and this total matches the corpus size later restated in the paper.

## Q33 (answerable, other)

**Q:** Using Mistral 7B's window size and number of layers, what is its theoretical attention span?

**Gold:** 4096 × 32 = 131,072 tokens (≈131K)  
**Gold pages:** mistral_7b_2023.pdf p2

- **live_demo:** abstained=False, proxy_correct=False, conflicts=0, cites: mistral_7b_2023.pdf p2

  > Mistral 7B’s sliding‑window attention with a window size of W = 4096 yields a theoretical attention span of approximately 131K tokens.

- **live_demo_no_verification:** abstained=False, proxy_correct=False, conflicts=0, cites: mistral_7b_2023.pdf p2/3

  > Mistral 7B’s sliding‑window attention with a window size of W = 4096 yields a theoretical attention span of approximately 131K tokens.

## Q34 (answerable, other)

**Q:** In the human evaluation, how many more times were Mistral 7B's outputs preferred than Llama 2 13B's?

**Gold:** 877 more (5020 vs 4143)  
**Gold pages:** mistral_7b_2023.pdf p4

- **live_demo:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

- **live_demo_no_verification:** abstained=False, proxy_correct=True, conflicts=0, cites: mistral_7b_2023.pdf p4/5, mistral_7b_2023.pdf p4/5, mistral_7b_2023.pdf p4/5

  > Mistral 7B's outputs were preferred 877 more times than Llama 2 13B's.

## Q35 (answerable, other)

**Q:** According to the Mistral paper, by how many points does Mistral 7B beat Llama 2 13B on MMLU?

**Gold:** 4.5 points (60.1% vs 55.6%)  
**Gold pages:** mistral_7b_2023.pdf p4

- **live_demo:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

- **live_demo_no_verification:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

## Q36 (answerable, other)

**Q:** BERT trains with 256 sequences of 512 tokens per batch. How many tokens is one batch?

**Gold:** 131,072 tokens. The paper states 128,000, which is an arithmetic error (256 × 512 = 131,072)  
**Gold pages:** bert_2018.pdf p13

- **live_demo:** abstained=False, proxy_correct=False, conflicts=0, cites: bert_2018.pdf p13

  > One batch contains 128,000 tokens.

- **live_demo_no_verification:** abstained=False, proxy_correct=False, conflicts=0, cites: bert_2018.pdf p13/14

  > One batch contains 128,000 tokens.

## Q37 (answerable, other)

**Q:** By how many points does Llama 2 70B improve on Llama 1 65B on MMLU?

**Gold:** 5.5 points (68.9 vs 63.4); the text says ≈5  
**Gold pages:** llama2_2023.pdf p8

- **live_demo:** abstained=False, proxy_correct=False, conflicts=0, cites: llama2_2023.pdf p8

  > Llama 2 70B improves on Llama 1 65B on MMLU by approximately 5 points.

- **live_demo_no_verification:** abstained=False, proxy_correct=False, conflicts=0, cites: llama2_2023.pdf p8

  > Llama 2 70B improves on Llama 1 65B on MMLU by approximately 5 points.

## Q38 (answerable, other)

**Q:** How many parameters does Gemma 7B have in total (embedding plus non-embedding)?

**Gold:** 8,538,074,112 (about 8.5B)  
**Gold pages:** gemma_2024.pdf p3

- **live_demo:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

- **live_demo_no_verification:** abstained=False, proxy_correct=True, conflicts=0, cites: gemma_2024.pdf p3, gemma_2024.pdf p3, gemma_2024.pdf p3

  > Gemma 7B has a total of 8,538,074,112 parameters, comprising 786,825,216 embedding parameters and 7,751,248,896 non-embedding parameters.

## Q39 (answerable, other)

**Q:** According to the Gemma report, by how many points does Gemma 7B beat Mistral 7B on MMLU?

**Gold:** 1.8 points (64.3 vs 62.5)  
**Gold pages:** gemma_2024.pdf p6

- **live_demo:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

- **live_demo_no_verification:** abstained=False, proxy_correct=False, conflicts=0, cites: gemma_2024.pdf p7, gemma_2024.pdf p7, gemma_2024.pdf p7

  > Gemma 7B beats Mistral 7B on MMLU by 0.4 points.

## Q40 (answerable, other)

**Q:** Llama 2 doubled Llama 1's context window. How many times larger than Llama 1's context is Mistral 7B's context length?

**Gold:** 4 times (8192 / 2048)  
**Gold pages:** llama2_2023.pdf p47, mistral_7b_2023.pdf p2

- **live_demo:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

- **live_demo_no_verification:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

## Q41 (contradictory, conflicting)

**Q:** What BLEU score does Transformer (big) achieve on WMT 2014 English-to-French?

**Gold:** None  
**Gold pages:** attention_2017.pdf p1, attention_2017.pdf p8

- **live_demo:** abstained=True, proxy_correct=, conflicts=3, cites: -

  > (no answer)

- **live_demo_no_verification:** abstained=False, proxy_correct=False, conflicts=1, cites: attention_2017.pdf p8, attention_2017.pdf p1

  > The provided evidence gives two different BLEU scores for the Transformer (big) on the WMT 2014 English-to-French task.

## Q42 (contradictory, conflicting)

**Q:** What is Llama 2 7B's MMLU score?

**Gold:** None  
**Gold pages:** llama2_2023.pdf p8, mistral_7b_2023.pdf p4

- **live_demo:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

- **live_demo_no_verification:** abstained=False, proxy_correct=False, conflicts=0, cites: llama2_2023.pdf p49

  > Llama 2 7B achieves an MMLU score of 45.3.

## Q43 (contradictory, conflicting)

**Q:** What is Llama 2 13B's MMLU score?

**Gold:** None  
**Gold pages:** llama2_2023.pdf p8, mistral_7b_2023.pdf p4

- **live_demo:** abstained=True, proxy_correct=, conflicts=1, cites: -

  > (no answer)

- **live_demo_no_verification:** abstained=False, proxy_correct=False, conflicts=1, cites: llama2_2023.pdf p49, mistral_7b_2023.pdf p4

  > The provided evidence gives two different MMLU scores for Llama 2 13B: 54.8 (from a table) and 55.6% (from another table).

## Q44 (unanswerable, insufficient_evidence)

**Q:** What MMLU score did GPT-5 get?

**Gold:** None  
**Gold pages:** 

- **live_demo:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

- **live_demo_no_verification:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

## Q45 (unanswerable, insufficient_evidence)

**Q:** How many tokens was Mistral 7B pretrained on?

**Gold:** None  
**Gold pages:** 

- **live_demo:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

- **live_demo_no_verification:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

## Q46 (unanswerable, insufficient_evidence)

**Q:** What MMLU score does BERT-Large achieve?

**Gold:** None  
**Gold pages:** 

- **live_demo:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

- **live_demo_no_verification:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

## Q47 (false_premise, insufficient_evidence)

**Q:** Why is BERT built as a decoder-only Transformer?

**Gold:** None  
**Gold pages:** bert_2018.pdf p1, bert_2018.pdf p4

- **live_demo:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

- **live_demo_no_verification:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

## Q48 (contradictory, conflicting)

**Q:** What is Mistral 7B's MMLU score?

**Gold:** None  
**Gold pages:** mistral_7b_2023.pdf p4, gemma_2024.pdf p6

- **live_demo:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

- **live_demo_no_verification:** abstained=False, proxy_correct=False, conflicts=0, cites: gemma_2024.pdf p7

  > Mistral 7B achieves an MMLU score of 64.2%.

## Q49 (false_premise, insufficient_evidence)

**Q:** Why was Llama 2 34B released only for commercial use?

**Gold:** None  
**Gold pages:** llama2_2023.pdf p4

- **live_demo:** abstained=False, proxy_correct=False, conflicts=0, cites: llama2_2023.pdf p4

  > The 34B variant was not released for research because Meta lacked sufficient time to thoroughly red‑team it and ensure safety, so they limited its release to commercial use only.

- **live_demo_no_verification:** abstained=False, proxy_correct=False, conflicts=0, cites: llama2_2023.pdf p4, llama2_2023.pdf p35

  > The 34B variant was not released for research because Meta lacked sufficient time to thoroughly red‑team it and ensure safety, so they limited its release to commercial use only.

## Q50 (false_premise, insufficient_evidence)

**Q:** How many NVIDIA GPUs were used to train Gemma?

**Gold:** None  
**Gold pages:** gemma_2024.pdf p3

- **live_demo:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)

- **live_demo_no_verification:** abstained=True, proxy_correct=, conflicts=0, cites: -

  > (no answer)
