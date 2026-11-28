# Does Compression Make Sarcasm Detectors Forget Conversational Context?


Sarcasm is hard to spot from a single sentence. The surrounding conversation often decides whether a remark is sincere or sarcastic. This project asks a practical question: when a context-aware sarcasm detector is compressed (distilled to a smaller model and quantized to low precision), does it still use the conversation, or does it quietly fall back to reading the last utterance only?

To answer it, the project builds an XLM-RoBERTa detector, proposes a Context-Contrastive Gated (CCG) architecture, compresses both plain and CCG models, and measures context use directly by swapping, removing or masking the context at test time. All primary hypotheses and statistical rules were written down before the test run, and the results are reported as they came out, including the ones that did not confirm the hypotheses.


### 1. Research Questions

| ID | Research Question |
|:---:|:---|
| P1 | Does CCG keep (non-inferior) with-context macro-F1 compared with a plain teacher? |
| P2 | Does CCG reduce Harm (how much a model's score changes when context is removed versus swapped)? |
| P3 | Under compression, does CCG lose less context sensitivity than the plain model? |

Secondary questions cover distillation (RQ2), quantization (RQ3), CCG ablations (RQ4) and context-faithful distillation (RQ5).

### 2. What is in the project
**Encoder:** xlm-roberta-base (12-layer teacher, 6-layer students).

**Models:** plain teacher, undistilled student, distilled student, and the CCG family (ccg_full, two CCG students, three ablations). See ARCHITECTURE.md.

**Compression:** knowledge distillation, plus simulated weight-only and weight+activation quantization (4-bit and 8-bit, group-wise 4-bit), and one real dynamic INT8 CPU variant.

**Counterfactual evaluation:** real context, shuffled context, no context at test time, and masked context.

**Statistics:** hierarchical paired bootstrap (seeds, then test items), 95% confidence intervals, Holm correction for multiple comparisons.

**Datasets:** MaSaC (Hindi-English), MUStARD (English), SARC 2.0 (negative control). See DATA.md.

### 3. Key results

Full numbers are in results/results_report.md. Macro-F1 is the mean over 5 seeds on the test split.

**With-context macro-F1, FP32**

| Model | MaSaC | MUStARD |
|:---|:---:|:---:|
| Teacher (plain, 12 layers) | 0.581 | 0.528 |
| Student, undistilled (6 layers) | 0.602 | 0.526 |
| Student, distilled (6 layers) | 0.600 | 0.570 |
| CCG full (12 layers) | 0.605 | 0.586 |
| CCG student, KD (6 layers) | 0.618 | 0.554 |
| CCG student, context-faithful KD (6 layers) | 0.613 | 0.569 |

**Effect of quantization (macro-F1)**

| Model | FP32 | W4 | W4g128 | W8+A8 | W4g128+A8 |
|:---|:---:|:---:|:---:|:---:|:---:|
| MaSaC, teacher | 0.581 | 0.564 | 0.578 | 0.579 | 0.566 |
| MaSaC, CCG full | 0.605 | 0.601 | 0.610 | 0.611 | 0.610 |
| MUStARD, teacher | 0.528 | 0.520 | 0.505 | 0.530 | 0.479 |
| MUStARD, CCG full | 0.586 | 0.521 | 0.566 | 0.586 | 0.563 |

**What the evidence supports**

- The pre-specified primary endpoints (P1–P3) were not confirmed. All of them are inconclusive after Holm correction on both MaSaC and MUStARD. The closest is P1 on MaSaC (CCG minus teacher macro-F1 = +0.024, adjusted p = 0.068).

- Context does help a plain model on MaSaC. Teacher context sensitivity is +0.049 (95% CI 0.031 to 0.067, Holm-adjusted p = 0.021). This is the only secondary result that survives correction.

- Compression is mostly benign for CCG on MaSaC, with 4-bit group-wise and 8-bit variants staying within about 0.01 of FP32. On MUStARD, plain per-channel 4-bit (W4) is the clear exception for CCG (0.586 → 0.521), and the plain teacher drops under the most aggressive variant (0.528 → 0.479).

- Distilled 6-layer students are competitive with the 12-layer teacher on macro-F1, but differences between students were not statistically significant after correction.

- The CCG gate hardly separates real from shuffled context. Mean gate value is 0.493 (real) versus 0.491 (shuffled) on MaSaC, and equal on MUStARD, so there is no clear evidence the gate learned to use context selectively.

- SARC behaves as a negative control: macro-F1 is about 0.49 (near chance) for both models, and only seed 42 completed.

Metric definitions: Sens = F1(real context) − F1(shuffled context), CB_test = F1(real) − F1(no context at test), Harm = F1(no context at test) − F1(shuffled).

### 4. Repository Structure

```text
.
├── README.md                         
├── ARCHITECTURE.md                   
├── DATA.md                           
├── requirements.txt                  
├── LICENSE
├── notebooks/
│   └── final_CAPSTONE_v3_REDUCED_COLAB.ipynb
│                                      
├── src/
│   └── sarcasm_context_compression.py 
├── results/
│   ├── results_report.md              
│   ├── tables/                        
│   └── figures/                       
└── docs/                              
```
### 5. Reproducing the experiments

The experiments were run on Google Colab with Google Drive. The notebook mounts Drive, so it is not a standalone script. src/sarcasm_context_compression.py is a plain-text export for reading and code review.

1. Prepare the three unified dataset files by following DATA.md, and place masac_*.pkl, mustard_*.pkl and sarc_*.pkl in MyDrive/unified/ (or MyDrive/data/unified/).
   
2. Open notebooks/Sarcasm_Context_Compression.ipynb in Colab and select a GPU runtime.
   
3. Edit only the first cell (K0): choose SEEDS_THIS_RUN. Runs are resumable, so finished trainings and predictions found on Drive are skipped after a disconnect.
   
4. Run all cells. Outputs go to results_v3/ on Drive, including manifest.json, which records the exact library versions used.
   
5. Package versions are pinned for transformers and accelerate in the notebook. see requirements.txt for the rest.

Dataset files and model checkpoints are not distributed with this repository.

### 6. Limitations

- Quantization variants other than DYN8CPU are simulated (fake quantization). They measure accuracy effects only, not real low-bit speed or memory gains.

- The final run used a reduced design to fit compute limits (for example fewer quantization variants for some models, ablations on MaSaC only, SARC with two model types). The deviations are listed at the top of results/results_report.md.

- SARC has a single completed seed (42), so its results are descriptive only.

- Some runs diverged during training and were restarted under a fixed rule (collapse threshold on validation AUC). The counts are in the results report.

- MUStARD is small, so its confidence intervals are wide. This is a main reason its endpoints are inconclusive.

- Results come from one codebase and one set of seeds, no external replication has been done.

### 7. Acknowledgements and license

Code is released under the MIT License (see LICENSE). The datasets are not included and remain under their original licenses.
