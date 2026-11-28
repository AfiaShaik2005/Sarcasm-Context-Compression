
# Architecture

This document describes the models, training losses, compression methods, and evaluation protocol. For a short overview, see [README.md](README.md); for the data format, see [DATA.md](DATA.md).

## 1. Models at a Glance

All models use `xlm-roberta-base` as the encoder. Teachers keep all 12 layers; students keep 6.

| Model | Family | Encoder Layers | Trained With | Initialised / Distilled From |
|:---|:---|:---:|:---|:---|
| `teacher` | Plain | 12 | With and without context | - |
| `student_undistilled` | Plain | 6 | With and without context | Teacher (initialisation only) |
| `student_distilled` | Plain | 6 | With and without context | Teacher (knowledge distillation) |
| `ccg_full` | CCG | 12 | With context | - |
| `ccg_student_kd` | CCG | 6 | With context | `ccg_full` (standard KD) |
| `ccg_student_cfd` | CCG | 6 | With context | `ccg_full` (context-faithful KD) |
| `ccg_gate`, `ccg_coh`, `ccg_rob` | CCG | 12 | With context | - (ablations, see Section 3.2) |

Every 6-layer student starts from its teacher: it copies the embeddings and every second encoder layer (layers 0, 2, 4, 6, 8, 10) and the classification head (for CCG students, also the gate and both heads). The undistilled student is then fine-tuned with ordinary labels only; the distilled students also learn from the teacher's outputs.

A **plain** model is the standard approach: encode `[context | target]` as a sentence pair and classify from the `[CLS]` vector.

## 2. Plain Input Format

```text
<s> speaker1: turn1 | speaker2: turn2 | speaker3: turn3 </s></s> target utterance </s>
```

The last 3 context turns are used. Without context, only `<s> target utterance </s>` is encoded.

## 3. Context-Contrastive Gated (CCG) Detector

CCG reads the example twice with the **same** encoder: once with the context (the pair view) and once with the target utterance alone (the utterance-only view). A learned gate then decides, per feature, how much to trust the context-aware reading versus the utterance-only reading.

```mermaid
flowchart TD
    A["Context + target<br/>(pair view)"] --> E1["XLM-R encoder"]
    B["Target only<br/>(utterance view)"] --> E2["XLM-R encoder<br/>(same weights)"]
    E1 --> HP["h_pair ([CLS])"]
    E2 --> HT["h_tgt ([CLS])"]
    HP --> G["Gate: g = sigmoid(W [h_pair ; h_tgt])"]
    HT --> G
    HP --> Z["z = h_tgt + g * (h_pair - h_tgt)"]
    HT --> Z
    G --> Z
    Z --> H1["Sarcasm head"]
    H1 --> L["Sarcasm logits"]
    HT --> H2["Same head on h_tgt"]
    H2 --> LT["Utterance-only logits"]
    HP --> C["Coherence head"]
    C --> LC["Real vs shuffled context"]
```

### Key Properties

- **Shared encoder:** Both views go through the same XLM-R weights, so CCG adds only a gate layer, a coherence layer, and a small classification head.
- **Gate:** `g = sigmoid(Linear([h_pair ; h_tgt]))`, one value per hidden dimension. The fused vector is `z = h_tgt + g * (h_pair - h_tgt)`, so when there is no context it reduces exactly to the utterance-only reading.
- **Sarcasm head:** Linear, tanh, linear, with dropout, applied to `z`. The same head is also applied to `h_tgt` alone.
- **Coherence head:** A linear layer on `h_pair` that predicts whether the context truly belongs to the target (1) or was swapped in from another dialogue (0).
- **Cost:** With context present, inference requires two encoder passes: one for the context-target pair and another for the target-only representation. This introduces additional computational overhead compared with a plain model. The actual overhead depends on sequence lengths and should be measured through the efficiency benchmark.

### 3.1 CCG Training Loss

During training, a third pass encodes a **shuffled-context** version of the same example (reusing `h_tgt`). The loss is:

```text
L =  CE(logits_real, y)                                   sarcasm loss (class-weighted)
   + lambda1 * CE(coherence: real -> 1, shuffled -> 0)    coherence term
   + lambda2 * KL(p_utterance_only || p_shuffled)          robustness term
   + lambda3 * CE(head(h_tgt), y)                          utterance-only reader loss
   + mu      * MSE(delta_student, delta_teacher)           context-faithful distillation (ccg_student_cfd only)
```

where `delta = margin(real context) - margin(shuffled context)` and `margin = logit(sarcastic) - logit(non-sarcastic)`. Rows without context are left out of the lambda1, lambda2, and mu terms.

- **Coherence term:** Teaches the model to notice whether context fits.
- **Robustness term:** Keeps predictions with a wrong context close to the utterance-only prediction, so a misleading context cannot push the answer far.
- **Context-faithful distillation:** Asks the student to reproduce the teacher's *change* between real and shuffled context, not only the teacher's predictions. This is the term meant to stop distillation from erasing context use.

**Frozen weights** (chosen on MaSaC, seed 42, validation only, before the test run):

| Parameter | Value |
|:---|---:|
| `lambda1` | 1.0 |
| `lambda2` | 0.3 |
| `lambda3` | 0.3 |
| `mu` | 1.0 |

The lambda pilot tried 3 values of lambda1 and 2 of lambda2; the mu pilot tried 3 values. The rule was: highest validation macro-F1, and within 0.005 of the best, the higher macro-F1 under shuffled context.

### 3.2 Ablations

| Ablation | Setting | What It Tests |
|:---|:---|:---|
| `ccg_gate` | `lambda1 = 0`, `lambda2 = 0` | Gate and utterance-only loss only |
| `ccg_coh` | `lambda2 = 0` | Gate plus coherence term |
| `ccg_rob` | `lambda1 = 0` | Gate plus robustness term |

Ablations run on MaSaC only, in FP32, with seeds 42, 13, and 2024.

## 4. Distillation

| Student | Loss |
|:---|:---|
| `student_distilled` | `0.5 * KD + 0.5 * CE` (temperature T = 2) |
| `ccg_student_kd` | Same KD + CE, plus the CCG lambda1, lambda2 and lambda3 terms |
| `ccg_student_cfd` | Same as `ccg_student_kd`, plus `mu * contrast-matching` term |

`ccg_student_kd` retains the lambda1, lambda2 and lambda3 terms. Therefore, `ccg_student_kd` versus `ccg_student_cfd` differs **only** by the additional mu contrast-matching term.


## 5. Quantization

Quantization is applied after training, to the weights (and optionally the activations) of the encoder.

| Variant | Weights | Activations | Implementation |
|:---|:---|:---|:---|
| `FP32` | Full precision | Full precision | Reference |
| `W4` | 4-bit per output channel (embeddings 8-bit) | - | Simulated |
| `W4g128` | 4-bit in groups of 128 (embeddings 8-bit) | - | Simulated |
| `W8+A8@all` | 8-bit | 8-bit, per token | Simulated |
| `W4g128+A8@all` | 4-bit in groups of 128 | 8-bit, per token | Simulated |
| `W4naive` | 4-bit per tensor (legacy diagnostic) | - | Simulated, MaSaC seed 42 only |
| `DYN8CPU` | Dynamic INT8 linear layers | Dynamic | **Real** INT8 kernels on CPU, MaSaC seed 42 only |

"Simulated" means *fake quantization*: values are rounded to the low-bit grid and stored back in floating point. It shows the accuracy effect of compression but gives no real speed or memory gain. Only `DYN8CPU` uses real INT8 kernels.

## 6. Evaluation Protocol

Every trained model is evaluated on the same test examples under several context conditions:

| Condition | Input |
|:---|:---|
| Real context | The true preceding turns |
| Shuffled context | Context swapped in from a different dialogue (5 shuffle seeds) |
| No context at test | Target only, given to a model trained with context |
| Masked context | Every context token replaced by `<mask>` (FP32 only, out of distribution) |

The decision threshold is tuned on validation macro-F1 and fixed for the test split.

### Evaluation Metrics

- **`Sens = F1(real) - F1(shuffled)`:** How much the score depends on getting the right context.
- **`CB_test = F1(real) - F1(no context at test)`:** How much context helps compared with removing it.
- **`Harm = F1(no context at test) - F1(shuffled)`:** How much a wrong context hurts compared with none.
- **Flip rates:** How often the predicted label changes when the context is shuffled or removed.

## 7. Pre-specified Endpoints and Statistics

| Endpoint | Quantity Compared | Supported If |
|:---|:---|:---|
| P1 | With-context macro-F1, `ccg_full` minus `teacher` (FP32) | CI lower bound above -0.01 (non-inferiority) |
| P2 | `Harm`, `ccg_full` minus `teacher` | CI upper bound below 0 (lower Harm) |
| P3 | Change in `Sens` under compression, CCG family minus plain family | CI lower bound above 0 |

P3 is evaluated for `ccg_full` versus `teacher` and `ccg_student_cfd` versus `student_distilled`, across four quantization variants.

**Statistical analysis:** Paired bootstrap with 10,000 resamples (resampling seeds first, then test items), 95% confidence intervals, and Holm correction across the endpoint family and across the secondary family.

## 8. Safeguards Built into the Notebook

- **Test lock:** The test split cannot be touched until the CCG configuration is frozen.
- **Frozen specification:** The endpoints and statistics are written to `endpoints_spec.json` at the first unlock, and the notebook refuses to run if they later change.
- **Leakage checks:** An assertion fails if any `group_id` appears in two splits.
- **Divergence rule:** A run whose validation AUC falls below 0.58 or that predicts a single class is retried (up to 3 attempts in total, with a lower learning rate on restarts).
- **Resumable runs:** Finished trainings and predictions are detected on Drive and skipped.

## 9. Training Settings

| Setting | Value |
|:---|:---|
| Epochs | 3 |
| Learning rate | `2e-5` (`1e-5` on restarts) |
| Effective batch size | 16 |
| Weight decay | 0.01 |
| Warm-up ratio | 0.1 |
| Maximum sequence length | 256 |
| MaSaC and MUStARD seeds | 42, 13, 2024, 7, 99 |
| SARC seeds | 42|
