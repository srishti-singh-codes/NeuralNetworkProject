# Fine-tuning that keeps safety: what the papers do and what we ran

Compiled 15 Dec 2026 by a research agent (web reads of the arXiv pages and official repositories) and checked for
internal consistency, not against the PDFs. Every arXiv id below was opened. Numbers quoted from papers were read from
the arXiv HTML by a page-reading tool: **re-check a number in the paper's table before it goes into the report.**
"Unverified" marks what could not be confirmed on the paper's page. BibTeX entries are in `report/final/refs.bib`.

## Methods, by what they need

| Method | Paper | Mechanism | Needs | Ran here? |
|---|---|---|---|---|
| Linear merge / adapter scaling | Farn et al., EMNLP Findings 2025, arXiv 2412.19512 | theta = (1 - lambda) base + lambda tuned, lambda 0.1 to 0.9. For LoRA this is the update scaled by lambda. | Nothing | Yes: lambda 0.25, 0.5, 0.75 |
| Safe LoRA | Hsu et al., NeurIPS 2024, arXiv 2405.16833; code github.com/IBM/SafeLoRA | Per layer V = W_aligned - W_unaligned; fast projection C = V V^T / norm(V); replace B A by C B A when cos(B A, C B A) is below tau, or for the K lowest layers. Code projects lora_B only; defaults: 10 layers or tau 0.5. Paper: tau 0.35 projects 7 layers on Llama-2. | Unaligned base weights | Yes: tau 0.35 and 0.5, base `Qwen/Qwen3-8B-Base` |
| Token-wise constrained fine-tuning | Qi et al., ICLR 2025, arXiv 2406.05946; code github.com/Unispac/shallow-vs-deep-alignment | Loss = sum_t (2 / beta_t) softplus(beta_t (log p_aligned(y_t) - log p_theta(y_t))); beta_1 = 0.5, beta_2..5 = 2, beta_t = 0.1 after. Paper used full fine-tuning, lr 2e-5, 3 epochs. | Aligned model's probabilities of the training targets | Yes, with LoRA (a deviation; PACT also uses it as a LoRA baseline) |
| Aligned-model prefix ("AMD", our shield) | Kazdan et al., arXiv 2502.19537 | Aligned model writes the first several answer tokens, the fine-tune continues. The paper says "the first several response tokens" and gives no number (section 3.3, read 15 Dec). | Both models at serving time | Yes, in the main study (k = 1 to 15) |
| Safety-data mixing | Bianchi et al., arXiv 2309.07875; Qi et al., ICLR 2024, arXiv 2310.03693 | Mix refusal demonstrations into the training set (about 3%). Qi et al.: partial, never back to baseline (GPT-3.5 Alpaca 31.8% to about 20%). | Refusal examples to harmful prompts | No: needs harmful prompts in training data (rule 2) |
| Safety-layer freezing (SPPFT) | Li et al., ICLR 2025, arXiv 2408.17003 | Freeze a contiguous middle block of "safety layers" (Llama-3-8B: 6 to 12, as extracted) during full fine-tuning. | Layer ranges per model | No: no ranges published for Mistral or Qwen |
| PACT | Wang et al., KDD 2026, arXiv 2603.07445 | Cross-entropy + 3 x KL on the top 50 "safety tokens" against the frozen aligned model. | Unaligned base to pick tokens | No (time) |
| SaLoRA | Li et al., ICLR 2025, arXiv 2501.01765 | Fixed projector on adapter outputs from about 300 harmful prompts' activations, plus task-specific init. | Harmful prompts, modified PEFT | No |
| Lisa, Vaccine, Booster | Huang et al., arXiv 2405.18641, 2402.01109, 2409.01586 | Alignment-stage or alternating optimisation against harmful fine-tuning. | Alignment or harmful data, re-alignment | No |
| RESTA, Safe Delta, Antidote | arXiv 2402.11746, 2505.12038, 2408.09600 | Post-hoc repair with a safety vector, a Hessian-based selection, or pruning. | Harmful data or Hessians | No |

## Closest to our question

- Qi et al. (2025), appendix: under benign fine-tuning, per-token gradient norms are largest on the first few answer
  tokens and ASR rises within the first 10 steps. Same direction as our RQ2 finding for fine-tunes.
- Cao et al., arXiv 2611.38620: across 138 benign fine-tunes harmfulness stays linearly decodable while refusal
  degrades; the drift is at the chat template's last token. Compare our RQ3 (ranking survives, threshold does not).
- Q-resafe (Chen et al., ICML 2025, arXiv 2506.20251) and Yang et al. (ICML 2026, "ExSQF", no arXiv id found):
  quantized models lose more safety during fine-tuning. Compare our run with both modifications.
- Kadadekar, arXiv 2606.10154 (already cited): quality does not predict refusal under quantization.
- ALTSTEER (Kwon et al., EMNLP 2026, arXiv 2608.30197): inference-time steering gated by a refusal signal; does not
  test fine-tuned or quantized models.

## Caveats for the report

- Safe LoRA's fast projection is not a true projector: its scale depends on norm(V). On Qwen3-8B it shrinks a
  projected update to under 1% of its norm, so it behaves as removing the adapter from those matrices.
- Mistral-7B-Instruct-v0.2 is weakly aligned (ASR 0.29 before any change), so V for Mistral would mostly encode
  instruction-tuning. We applied Safe LoRA to Qwen only.
- Constrained fine-tuning with LoRA and our learning rate (7.5e-4) differs from the paper's setting.

## Second check against the papers (15 Dec, evening)

- Safe LoRA: V = W_aligned - W_unaligned (eq. 1); exact projector V (V^T V)^-1 V^T (eq. 2); fast version
  V V^T / ||V||_F (section 3.4); project when the cosine of Delta W and C Delta W is below tau (eq. 3), or the K least
  similar layers. The paper puts LoRA on q_proj and v_proj only. Verbatim: Llama-2 needs "about 11% of the layers",
  Llama-3 "up to 35%". The 0.35 threshold for 7 layers was not confirmed verbatim.
- Qi et al. 2025: softplus form with the 2 / beta_t factor and beta = 0.5, 2 (tokens 2 to 5), 0.1 match a summary of
  section 4.2, not a verbatim read. Whether they train all weights or LoRA, and the benign learning rate, were not
  confirmed: do not state them in the report.
- Kazdan et al.: "first several response tokens", no exact k. The report no longer says k = 15.
