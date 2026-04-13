# Predicting Depression Risk from Open-Ended Text Responses

A two-stage XGBoost pipeline that combines RoBERTa semantic embeddings of free-text answers with participant age to predict PHQ depression scores and classify high- vs. low-risk individuals.

## Overview

This repository contains the code, results, and presentation materials for a research project on text-based depression screening. The pipeline uses contextual embeddings from a pretrained transformer fed into gradient-boosted trees, providing both semantic depth and interpretability — bridging the gap between bag-of-words methods (LIWC) and opaque LLM prompting approaches.

## Headline Results

| Metric | Value |
|---|---|
| Regression test RMSE | **4.99** |
| Classification test accuracy | **76%** |
| Macro F1 | **0.76** |

Top predictive questions map directly onto PHQ-9 symptom domains: **Q2 Self-worth**, **Q8 Energy**, **Q6 Mood**, **Q0 Cognition**.

## Method

The pipeline has two stages:

1. **Stage 1 — per-question models.** Each open-ended answer is encoded with RoBERTa-base (mean pooling, 768-dim). One XGBoost regressor is trained per question. K-fold cross-validation produces out-of-fold (OOF) score predictions, preventing leakage into Stage 2.
2. **Stage 2 — final stacker.** An XGBoost model takes age + the 9 OOF scores (NaN for unanswered questions) and outputs both a continuous PHQ prediction and a binary high/low-risk classification. XGBoost's native missing-value handling is used for unanswered questions.

An optional extension adds 7 emotion features from `emotion-english-distilroberta-base`. In our experiments this slightly improved regression (RMSE 4.83) but decreased classification accuracy (73%), suggesting affective signal is already encoded in the RoBERTa embeddings.

## Dataset

- **Source:** HSP (Human Subject Pool) dataset
- **Size:** 885 → 883 participants after outlier removal
- **Features:** age, responses to 9 open-ended PHQ-aligned questions (each participant answered 5 of 9), PHQ score
- The dataset is not included in this repo for privacy reasons. Place your own data in `data/` following the schema described in `data/README.md`.


## The 9 Questions

| ID | Domain | Maps to PHQ-9 |
|---|---|---|
| Q0 | Cognition | Concentration, decision-making |
| Q1 | Interest | Anhedonia |
| Q2 | Self-worth | Feelings about self |
| Q3 | Psychomotor | Restlessness, slowing |
| Q4 | Life satisfaction | Global wellbeing |
| Q5 | Appetite | Eating changes |
| Q6 | Mood | Depressed mood |
| Q7 | Sleep | Sleep disturbance |
| Q8 | Energy | Fatigue |

## Limitations

- Sample size (~883) is modest by deep learning standards
- RoBERTa is not fine-tuned on mental health text
- PHQ is a self-report instrument, not a clinical diagnosis
- Emotion model is trained on general English, not introspective text
- Generalization to other populations and languages remains to be validated

## References

- Lan et al. (2025). *Depression detection on social media with large language models.* [arXiv:2403.10750](https://doi.org/10.48550/arxiv.2403.10750)
- Omar & Levkovich (2025). Exploring the efficacy and potential of large language models for depression: A systematic review. *Journal of Affective Disorders*, 371, 234–244.
- Ding et al. (2025). Identifying psychiatric manifestations in outpatients with depression and anxiety: a large language model-based approach. *Npj Mental Health Research*, 4(1), 63.
- Hur et al. (2024). Language sentiment predicts changes in depressive symptoms. *PNAS*, 121(39), e2321321121.

