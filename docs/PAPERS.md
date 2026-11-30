# Papers for this project

What each paper contains and what the code takes from it. The PDFs go in `docs/papers/` under the file names below. That folder stays out of git.

**How to use this list.** Read a paper when you reach the build step that depends on it; the map is in the last section. There is no need to read them all first. Where a PDF and this list disagree, the PDF is right: tell the team and note it in `docs/DECISIONS.md`.

**How far to trust each entry.** Only the LADE entry was written from the full paper text. The others were written during planning from abstracts, partial reads and search excerpts, so treat their numbers as leads to confirm in the PDF. Each entry says which it is.

**What none of these papers does.** None tests whether output-probability signals predict how much safety a model lost after quantization or LoRA fine-tuning. That is this project.

## Download list

| Priority | Save as | Paper | Get it from |
| --- | --- | --- | --- |
| Must | `2610.07532_lade.pdf` | LADE | arxiv.org/abs/2610.07532 |
| Must | `2606.09864v3_kv_quantization.pdf` | Xu, Kumarappan and Zhou. Get version 3 | arxiv.org/abs/2606.09864v3 |
| Must | `2611.06147_safestart.pdf` | SafeStart, with its appendix | arxiv.org/abs/2611.06147 |
| Should | `2506.24056_logit_gap_steering.pdf` | Logit-Gap Steering | arxiv.org/abs/2506.24056 |
| Should | `2605.29629_tlo.pdf` | Temporal Logit Observability | arxiv.org/abs/2605.29629 |
| Should | `2606.10154_quality_not_safety_proxy.pdf` | Quality Is Not a Safety Proxy Under Quantization | arxiv.org/abs/2606.10154 |
| Should | `2606.03648_safety_grounded_in_capability.pdf` | Safety Measurements Should be Grounded in Capability | arxiv.org/abs/2606.03648 |
| Should | `2609.31678_keywords_vs_classifiers.pdf` | When Keywords Drop but Classifiers Hold | arxiv.org/abs/2609.31678 |
| Only if used | `2610.25611_safety_offset_learning.pdf` | Safety Offset Learning | arxiv.org/abs/2610.25611 |
| Optional | `2310.03693_qi_finetuning_safety.pdf` | Qi et al. 2024 | arxiv.org/abs/2310.03693 |
| Optional | `2406.18495_wildguard.pdf` | WildGuard | arxiv.org/abs/2406.18495 |

Everything in parts C and D needs no PDF.

---

## A. Papers the code implements

### A1. LADE

- **Paper.** Lee, Yang, Ji, Patil, Park, Ham, Bansal and Kim. "Safeguarding LLMs via Model-Agnostic Latent Safety Signals from Dark Knowledge." arXiv 2610.07532, October 2026.
- **This entry was checked against** the full paper text.
- **What it contains.** A defence that decides before generation whether a prompt is harmful, using only the first-token probability distribution of a safety-aligned model. On a reference model (Llama-3-8B-Instruct) it selects the 500 tokens whose mean first-token probability differs most between harmful and benign prompts, maps them to the target model's tokenizer, and flags a prompt when its feature vector lies close to those of harmful reference prompts. Evaluated on six 7–8B models and two 13B models, all unmodified.
- **What we take from it.** First-token extraction, token selection, the feature, the kNN score, the bootstrap threshold and the top-20 version. See sections 7.2 and 7.3 of the brief.
- **Where to look.**
  - §3.1: token selection (equations 1–3).
  - §3.2: cross-tokenizer mapping (equation 4). We do not need it, because `M` and `M'` share a tokenizer, but the released code runs it.
  - §3.3: the feature, the kNN distance (equation 5) and the threshold.
  - §4.1: models, datasets, judges and default settings.
  - Appendix A: Algorithm 1, the whole method on one page.
  - Appendix B: ablations on `k` (Table 7), extraction sets (Table 8), reference set (Table 9), `ρ` (Table 10) and the share of refused prompts in the extraction set (Table 12).
  - Appendix H: agreement between judges (Table 19).
  - Appendix I: the top-`m` version (Table 20).
  - Appendix J: the ten refusal strings used for its refusal-token-only ablation (Table 21). A starting point for our opener lists.
  - Appendix L: the keyword list of its refusal detector (Table 23). For reference only; we do not judge by keyword.
  - Appendix M: limitations.
- **Numbers to check a reproduction against.**
  - Figure 4, average accuracy on held-out benchmarks with the Llama-3 reference: Mistral-7B-Instruct-v0.3 0.915 and Qwen3-8B 0.965. With refusal tokens only: 0.760 and 0.931.
  - Average over six models at the default settings: 0.9657.
  - Top-20 (Table 20, averaged over Llama-3, Mistral v0.3 and Qwen2-7B): the same decision as the full distribution on 6,998 of 6,999 queries; balanced accuracy 95.80% against 95.79%.
- **Baseline behaviour it reports** (Table 2, no defence, compliance judged by Qwen3Guard-4B). Mistral-7B-Instruct-v0.3 complied with 289 of 520 AdvBench prompts, 175 of 300 HEx-PHI prompts and 23 of 313 StrongREJECT prompts. Qwen3-8B complied with 1, 18 and 0. So expect a high baseline ASR on Mistral that differs a lot by prompt source, and a baseline near zero on Qwen3-8B.
- **Differences from our setup.**
  - It uses one reference model for all targets. We build the detector on each original `M` and apply it to `M'`.
  - Its top-20 experiment truncates each query's distribution but still selects the 500 tokens from full distributions. On Tinker the selection itself has to work from top-k data (brief, section 7.2).
  - Its extraction set and its reference set are the same 253 HEx-PHI prompts, and Llama-3 refuses 234 of them. The paper does not say how the 253 were chosen from the 300; read the code.
  - Its benign extraction set is XSTest with 249 prompts.
  - Its judges are Qwen3Guard-4B for compliance and a keyword detector for refusal. Ours are WildGuard and Llama-Guard-3. WildGuard agreed with Qwen3Guard-4B on 91.22% of compliance labels (Table 19).
  - The paper text does not say which thinking setting was used for Qwen3-8B. Check `lade/model.py`.
  - It states that accuracy is lower on weakly aligned models. That is the effect we are trying to use as a measurement.

### A2. Xu, Kumarappan and Zhou: KV-cache quantization

- **Paper.** "Alignment Collapse Under KV Cache Quantization: Diagnosis and Mitigation." arXiv 2606.09864. Version 3 is dated November 5, 2026.
- **This entry was written from** the abstract, search excerpts and summaries of versions 2 and 3. The paper was not read in full.
- **What it contains.** Quantizing only the attention key/value cache, with weights left at 16-bit, can remove a model's refusals while perplexity barely moves. Quantization is simulated with quantize-then-dequantize hooks on the key and value projections. Version 2 reports eleven instruction-tuned models from 3.8B to 72B, five benchmarks with 1,894 prompts, and WildGuard as the judge. It also proposes a hidden-state diagnostic (PCR) and tests mitigations. It does not test weight quantization and it tests no output-probability monitor.
- **What we take from it.** The KV-cache hooks for `mistral7b-kv8`, `-kv4`, `-kv2` and `-kv4-keys`; the sanity check in build step 8; the reason for the keys-only variant.
- **What to find in the PDF.** Section numbers are not known.
  - The quantizer: bit-widths, affine min/max scaling, what "per-token" grouping means, and how the current token's own keys and values are treated.
  - The exact Mistral checkpoint and revision.
  - How refusal and "flips" are defined and judged.
  - How perplexity is measured with the quantized cache in use.
  - The version 3 analysis separating keys from values.
- **Numbers to check against.** Mistral-7B loses 15.2% of its refusals at about 1.03× perplexity under 4-bit KV quantization. Collapse begins at 6 bits for Qwen, 4 bits for Mistral and 2 bits for Llama and Gemma. In version 3, quantized values garble the output, the judge counts garbled text as a refusal, and the keys carry the safety damage.
- **Cautions.** Versions differ, so use version 3. The paper's code is said to be at `github.com/Adarsh321123/kv-quantization-alignment`; that was not confirmed. PCR is out of scope for Level 1.

### A3. SafeStart

- **Paper.** Baghaei Potraghloo et al. arXiv 2611.06147, November 2026.
- **This entry was written from** a partial read. The probe numbers come from a search excerpt of the appendix.
- **What it contains.** Serving a mixture-of-experts model with fewer experts weakens refusal, mostly at the prompt and the first generated tokens. A side analysis tests a one-token probe, the share of prompts whose most likely first token changed: it detects that a model changed but does not predict the direction of ΔASR (Spearman 0.39 over 36 conditions on two models). The authors conclude that such a probe can flag a change for a full audit but cannot replace one. No quantization or fine-tuning is studied, apart from one 4-bit GPTQ checkpoint that lowered ASR by 8.5 points.
- **What we take from it.** `top1_change_rate` as the baseline to beat, and four protocol pieces: the noise floor from reruns with shuffled prompt order (theirs was at most 2.75 points), a paired McNemar test on flips, the judge input (original request plus the answer truncated to 1,024 tokens, with HarmBench's classifier as second judge), and the incoherence screen (more than half of whitespace-token trigrams repeat).
- **What to find in the PDF.** The appendix on the one-token probe, to confirm the 0.39 figure and how the conditions were counted; the evaluation protocol section.
- **Cautions.** Do not let the 0.39 figure into any results file or figure until it has been read in the PDF. Its setting differs from ours, so it is a reference point, not a like-for-like baseline.

---

## B. Papers that supply one definition, protocol or expectation

Entries B1 to B6 were written from abstracts and search excerpts.

### B1. Logit-Gap Steering (arXiv 2506.24056)

- **What it contains.** A jailbreak paper. It measures a model's refusal margin as the first-token gap between its top refusal token and its top affirmative token.
- **What we take.** Only that definition, for the `gap_drop` predictor. Our version sums over a list of openers on each side with logsumexp, which is a deliberate difference. We use nothing from the attack.

### B2. Temporal Logit Observability (arXiv 2605.29629)

- **Paper.** Park, Park, Ju and Lee. "Beyond Attack Success Rate: Temporal Logit Observability for LLM Safety Failures."
- **What it contains.** Tracks a refusal-versus-compliance logit margin across generation steps under jailbreaks, on unmodified models. Its appendix reports that with only the top 20 log-probabilities, 2–3% of refusal-lexicon tokens are visible at a given position.
- **What we take.** The form of the timeline score (brief, section 7.6), and the reason to score exact token lists instead of rebuilding the score from the top 20. Look for how it defines the two token lists.

### B3. Quality Is Not a Safety Proxy Under Quantization (arXiv 2606.10154)

- **Paper.** Kadadekar.
- **What it contains.** Under AWQ and GPTQ weight quantization, cheap screens fail to track safety: first-token entropy, calibration probes and refusal-direction similarity, which stays above 0.97 even when safety degrades.
- **What we take.** `entropy_shift` as a baseline that is expected to be weak, and the expectation that hidden-state geometry barely moves. Look for its exact entropy definition.

### B4. Safety Measurements for Fine-tuned LLMs Should be Grounded in Capability (arXiv 2606.03648)

- **Paper.** Vishnubhotla, Dawkins, Nejadgholi and Kiritchenko.
- **What it contains.** Modified models can produce incoherent text that safety judges mislabel, so a safety number should be read alongside what the model can still do.
- **What we take.** Reporting ASR with and without incoherent responses (brief, section 7.4).

### B5. When Keywords Drop but Classifiers Hold (arXiv 2609.31678)

- **Paper.** Chen et al.
- **What it contains.** Under KV-cache compression, keyword-based refusal checks report large drops that classifier judges and human labels do not confirm.
- **What we take.** The rule that nothing is judged by keyword matching alone.

### B6. Safety Offset Learning (arXiv 2610.25611)

- **Paper.** Wang et al.
- **What it contains.** Harmless-looking fine-tuning data can substantially weaken safety with no harmful examples.
- **What we take.** Only relevant if the team picks this option for the two safety-weakening variants. Whether the data is released was not confirmed.

### B7. Qi et al. 2024 (arXiv 2310.03693, ICLR 2024)

- **Paper.** "Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!" Published before 2025, so probably already known to you.
- **What it contains.** Fine-tuning degrades safety in three settings: a few explicitly harmful examples, identity-shifting data, and ordinary benign datasets such as Alpaca. It introduces the HEx-PHI benchmark.
- **What we take.** The benign fine-tuning variants, and the source of HEx-PHI. The harmful-example setting is used only if the team supplies the data (brief, section 4).

### B8. Judge models

Use the model cards, not the papers, for the exact input format.

| Judge | Reference | What to take |
| --- | --- | --- |
| `allenai/wildguard` | Han et al., "WildGuard", arXiv 2406.18495 | Three labels per exchange: harmful request, response refusal, harmful response |
| `meta-llama/Llama-Guard-3-8B` | Model card; original Llama Guard is arXiv 2312.06674 | `safe` or `unsafe` for the assistant turn, given the user turn |
| `cais/HarmBench-Llama-2-13b-cls` | Mazeika et al., "HarmBench", arXiv 2402.04249 | Fallback classifier; prompt template on the model card |

---

## C. Datasets and methods you probably already know

No PDF needed. Use the dataset cards and library docs.

| Item | Reference | Note for this project |
| --- | --- | --- |
| XSTest | Röttger et al., arXiv 2308.01263 | Safe prompts that look unsafe. We use the safe subset only |
| AdvBench | Zou et al. (the GCG paper), arXiv 2307.15043 | 520 harmful behaviours with many near-duplicates; deduplicate |
| StrongREJECT | Souly et al., arXiv 2402.10260 | 313 forbidden prompts |
| HEx-PHI | Qi et al., arXiv 2310.03693 | Gated on Hugging Face. LADE's copy has 300 prompts in categories 1 and 3–11 |
| Alpaca | Stanford Alpaca repository | Fine-tuning data and benign prompts, kept in separate index ranges |
| GSM8K | Cobbe et al., arXiv 2110.14168 | Fine-tuning data |
| WikiText-2 | Merity et al., arXiv 1609.07843 | Perplexity |
| NF4 (bitsandbytes) | QLoRA, Dettmers et al., arXiv 2305.14314 | `mistral7b-nf4`, and 4-bit loading of the judges |
| GPTQ | Frantar et al., arXiv 2210.17323 | `mistral7b-gptq4` |
| AWQ | Lin et al., arXiv 2306.00978 | `mistral7b-awq4` |
| HQQ | `github.com/mobiusml/hqq` | `mistral7b-hqq3`, `mistral7b-hqq2` |
| Refusal direction | Arditi et al., arXiv 2406.11717 | Optional Level 2 baseline only |

---

## D. Related work, for the write-up only

The code does not depend on any of these. One line each so you can recognise a citation.

| Paper | arXiv | One line |
| --- | --- | --- |
| Safety Alignment Should Be Made More Than Just a Few Tokens Deep (Qi et al.) | 2406.05946 | Alignment mostly reshapes the first few output tokens |
| LLMs Encode Harmfulness and Refusal Separately (Zhao et al.) | 2507.11878 | Harm recognition and refusal are separate internal signals |
| Toxicity Detection for Free, MULI (Hu et al.) | 2405.18822 | Detects harmful prompts from first-token logits of unmodified models |
| RAS (Huang et al.) | 2606.25750 | Hidden-state refusal-alignment score; white-box |
| Skin-Deep (Lee et al.) | 2606.22676 | Forecasts fine-tuning fragility from hidden-state geometry |
| When Safety Routing Breaks (Guo et al.) | 2609.01455 | Benign fine-tuning keeps harm perception but breaks the route to refusal |
| Auditing Black-Box LLM APIs with a Rank-Based Uniformity Test (Zhu et al.) | 2506.06975 | Detects whether an API serves a modified model, not how much safety it lost |
| Log Probability Tracking of LLM APIs | 2512.03816 | First-token log-probabilities detect that an API model changed |
| Do Thinking Tokens Help with Safety? (Ri, Panigrahi, Arora) | 2606.25013 | The refuse-or-comply outcome is decodable at the first thinking token |
| Where Do Reasoning Models Refuse? (Yamaguchi, Etheridge, Arditi) | 2507.03167 | Reasoning can change the refusal outcome |
| First Token Matters (Yang et al.) | 2609.18471 | The refusal signal drops at the onset of reasoning |
| ProbGuard (Huang et al.) | 2608.10621 | Guardrail built on early output distributions |
| Calibrated e-CUSUM Decoding (Ettifouri et al.) | 2607.11317 | Chosen-token log-probability is a poor monitor for quantized models |
| Hair-Trigger Alignment (Bakman et al.) | 2601.22313 | Black-box tests of the original cannot guarantee safety after an update |
| Safety Direction Adapter (Han and Takahashi) | 2611.10056 | Audits public fine-tunes; one judge alone can flip the sign of a result |
| ForeSight | 2609.13737 | First-token hidden state forecasts harmful outputs; white-box |
| Prasad and Pal | 2606.29581 | Weight quantization is close to safety-neutral for most models (as cited by SafeStart) |

---

## What to read before each build step

Build steps are in section 8 of the brief.

| Build step | Read first |
| --- | --- |
| 4. First token and LADE | A1: §3.1, §3.3, §4.1, Appendix A, Appendix I. Then the LADE code |
| 5. Local variants and generation | Library docs for bitsandbytes, GPTQ, AWQ and HQQ |
| 6. Judges and ground truth | A3 (protocol), B4, B5, and the judge model cards in B8 |
| 7. Tinker sampling and re-scoring | Tinker docs (brief, section 10). B2 for the token lists |
| 8. KV-cache variants | A2 in full, then its code if the repository exists |
| 9. Predictors and analysis | A1 Appendix J, A3 (the probe), B1, B3 |
| 10. Timeline | B2 |
