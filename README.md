Does Compression Make Sarcasm Detectors Forget Conversational Context?

1. Overview

This project investigates whether model compression affects a sarcasm detection model's ability to retain and use conversational context.
Sarcasm is often difficult to identify from an utterance alone. The surrounding conversation can provide important information about the speaker's intent. 
This work studies how different model configurations and compression techniques affect context-dependent sarcasm detection.

Research Objectives
- Study the effect of model compression on sarcasm detection.
- Evaluate how well compressed models retain conversational context.
- Compare context-aware and target-only model behaviour.
- Analyse model performance under different context perturbation conditions.

2. Datasets

The experiments use three datasets:
1. MaSaC
2. MUStARD
3. SARC 2.0

The datasets are processed into a unified format for experimentation. Original dataset files are not included in this repository.

4. Methodology
   
The project uses XLM-RoBERTa as its encoder and investigates teacher and student model configurations.
A proposed Context-Contrastive Gated (CCG) architecture combines representations from:
- The conversational context and target utterance.
- The target utterance alone.
The project also evaluates different training objectives, compression configurations, and context conditions.

5. Evaluation
   
The evaluation considers:
- Normal inference with conversational context.
- Shuffled conversational context.
- Target-only inference.
- Masked conversational context.
Statistical evaluation includes paired bootstrap confidence intervals and multiple-comparison correction.

6. Repository Structure
   
The repository contains the research notebook, Python script, architecture documentation, dataset information, results, and supporting figures.

7. Reproducibility
   
The experiments were developed using Google Colab and Google Drive. Dataset files and model checkpoints are not distributed with this repository.
Refer to `DATA.md` and `requirements.txt` for dataset preparation and environment information.
