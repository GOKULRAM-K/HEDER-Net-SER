# 3_emotion2vec_TAO_et_al.ipynb — SOTA Emotion2vec+ Baseline Evaluation

## 1. Executive Summary & Purpose

The `3_emotion2vec_TAO_et_al.ipynb` notebook implements the benchmark evaluation of **emotion2vec+** (`iic/emotion2vec_plus_base`), the current state-of-the-art (SOTA) self-supervised speech emotion foundation model developed by FunASR / ModelScope (Alibaba Group). 
 
It evaluates emotion representation capabilities under the exact Phase 3/4 speaker-disjoint protocol ($8,498$ harmonized utterances, 115 speakers, 6 core emotions) using both **5-Fold Stratified Linear Probing** and **Deep Fine-Tuned Representation Probing**.

---

## 2. Pretrained Model Architecture & Feature Extraction

### 2.1 Model Specifications
- **Model Name**: `iic/emotion2vec_plus_base`
- **Framework**: FunASR (`v1.4.14`), ModelScope Engine.
- **Model Checkpoint**: 11 core snapshot files loaded from ModelScope Hub.
- **Modality Encoder**: Audio Conv Sub-sampling + Alibi Relative Positional Encoder + Transformer Context Encoder.
- **Representation Dimensions**:
  - Frame-level features: $\mathbf{X}_i \in \mathbb{R}^{T_i \times 768}$.
  - Utterance-level features: $\mathbf{h}_i \in \mathbb{R}^{768}$ (Mean-pooled over frames).
  - Feature File: `project/phase_4/emotion2vec/emotion2vec_plus_base_utterance_768d.npy` ($\mathbf{H} \in \mathbb{R}^{8498 \times 768}$, SHA256: `bc5f3c240a3cda9a07f587d26ad7a157e2670e31f7caeec2a70a28ea437723f3`).

---

## 3. Evaluation Experiments & Results

### 3.1 Experiment 1: 5-Fold Stratified Linear Probing

Using `StratifiedGroupKFold` ($K=5$) on `speaker_id` with a `StandardScaler` + `LogisticRegression` classifier:

| Fold Index | Validation Accuracy | Balanced Accuracy | Macro-F1 Score |
| :---: | :---: | :---: | :---: |
| **Fold 1** | 0.910588 | 0.911637 | 0.911591 |
| **Fold 2** | 0.898824 | 0.900549 | 0.899185 |
| **Fold 3** | 0.896471 | 0.897405 | 0.896545 |
| **Fold 4** | **0.914656** | **0.915521** | **0.915658** |
| **Fold 5** | 0.911713 | 0.913179 | 0.912423 |
| **Mean $\pm$ Std** | **$0.906450 \pm 0.008214$** | **$0.907658 \pm 0.008121$** | **$0.907080 \pm 0.008599$** |

### 3.2 Experiment 2: Deep Fine-Tuned Neural Classifier

A deep neural emotion classification head was trained on frozen emotion2vec+ features over 100 epochs using the speaker-disjoint train/val split (5,080 train / 1,690 val):

| Epoch | Train F1 | Val Accuracy | Val Macro-F1 | Reconstruction Loss | Classification Loss | Best F1 Record |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 001 | 0.7638 | 0.9254 | 0.9263 | 0.0616 | 0.2573 | 0.9263 @ 1 |
| 004 | 0.9036 | 0.9320 | 0.9326 | 0.0417 | 0.2442 | 0.9326 @ 4 |
| 006 | 0.9034 | 0.9325 | 0.9332 | 0.0355 | 0.2379 | 0.9332 @ 6 |
| **009** | **0.9062** | **0.9331** | **0.9339** | **0.0303** | **0.2402** | **0.9339 @ 9 (Peak)** |
| 010 | 0.9041 | 0.9308 | 0.9314 | 0.0335 | 0.2358 | 0.9339 @ 9 |
| 012 | 0.9029 | 0.9308 | 0.9315 | 0.0308 | 0.2339 | 0.9339 @ 9 |
| 013 | 0.9039 | 0.9290 | 0.9297 | 0.0282 | 0.2363 | 0.9339 @ 9 |

---

## 4. Key Findings & SOTA Baseline Benchmarks

1. **High Inherent Emotional Discriminability**:
   `emotion2vec+` demonstrates exceptional zero-shot / linear probing emotion recognition capabilities, achieving **$90.71\%$ Macro-F1** with a simple linear model.
2. **Peak Neural Classification Performance**:
   Deep classification probing achieves **$93.39\%$ Macro-F1** ($93.31\%$ Accuracy) on speaker-disjoint validation speech.
3. **Role in Downstream Disentanglement**:
   Because `emotion2vec+` provides rich frame-level temporal embeddings ($\mathbf{X} \in \mathbb{R}^{T \times 768}$), it is selected as the **primary frozen feature backbone for HEDER-Net** (Phase 4).

---

## 5. Pipeline Diagram

```mermaid
flowchart TD
    subgraph Data ["Frozen Input Dataset"]
        D1["Master Harmonized Metadata: 8,498 Utterances"]
        D2["16kHz Raw Audio Files (RAVDESS + CREMA-D)"]
    end

    subgraph ModelScope ["ModelScope / FunASR Hub"]
        M1["iic/emotion2vec_plus_base (Snapshot Master)"]
        M2["Modality Encoders + Relative Positional Encoders"]
    end

    subgraph FeatureExt ["Feature Caching Pipeline"]
        D2 & M1 & M2 --> F1["Extract Frame Features: T x 768"]
        F1 --> F2["Temporal Mean Pooling: (8498, 768)"]
        F2 --> F3["Save Matrix & SHA256 Verification"]
    end

    subgraph Probing ["Benchmark Probing Experiments"]
        F3 --> E1["5-Fold Stratified Linear Probe: Mean Macro-F1 = 90.71%"]
        F3 --> E2["100-Epoch Deep Neural Probe: Peak Macro-F1 = 93.39%"]
    end
```

---

## 6. Output Artifacts

| Artifact Path | Format | Description |
| :--- | :--- | :--- |
| `project/phase_4/emotion2vec/emotion2vec_plus_base_utterance_768d.npy` | NumPy Binary | 768-dim utterance feature matrix $(8498, 768)$. |
| `project/phase_4/emotion2vec/frame_features/*.npy` | Directory of NumPy | 8,498 individual frame-level feature matrices ($T_i \times 768$). |
