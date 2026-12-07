# Project Story — End-to-End Research Journey & Development Flow

## Executive Overview
This document tells the high-level story of our research project: **disentangling emotion from speaker identity and speech content in Speech Emotion Recognition (SER)**. 

Rather than focusing on raw statistical output tables, this narrative explains how the project developed step-by-step—from initial multi-corpus data building and foundation feature extraction, to diagnostic entanglement probing, novel architecture design (AEP and HEDER-Net), edge model compression, and final post-hoc explainability.

---

## The Abstract Research Narrative: Phase-by-Phase

```mermaid
flowchart LR
    A["1. Data Ingestion & Harmonization\n(CREMA-D + RAVDESS → 8,498 Samples)"] --> B["2. Feature Extraction & AEP\n(HuBERT & Emotion2vec+ Features)"]
    B --> C["3. Entanglement Diagnostic\n(5-Fold Probes for Emotion, Speaker, Content)"]
    C --> D["4. HEDER-Net Architecture\n(Dual Static-Dynamic & Variational Disentanglement)"]
    D --> E["5. Edge Compression & Quantization\n(Tensor-Train & INT8 Dynamic Quantization)"]
    E --> F["6. Post-Hoc Explainability (XAI)\n(Gradient × Input & Faithfulness Masking)"]
```

---

### Step 1: Data Acquisition, Harmonization, & Strict Partitioning (`1_Info.md`)
- **The Problem**: Speech audio datasets (CREMA-D and RAVDESS) differ in sample rates, file structures, speaker demographics, and emotion labels. Standard random splits cause speaker overlap, leading models to memorize speaker voices rather than learn true emotional cues.
- **What Was Done**:
  - Ingested 10,322 raw audio files from CREMA-D and RAVDESS.
  - Harmonized labels into a unified **6-emotion taxonomy**: `Anger`, `Disgust`, `Fear`, `Happiness`, `Sadness`, `Neutral` (formally excluding non-shared categories like RAVDESS `calm` and `surprise`).
  - Standardized all audio waveforms into single-channel 16 kHz mono WAV format, yielding **8,498 total audio files**.
  - Established a strict **5-fold Stratified Group K-Fold split** based on speaker ID, guaranteeing **0.0% speaker overlap** between training, validation, and testing sets.

---

### Step 2: Baseline Feature Extraction & Early Model Development (`1_Info.md` & `2_AEP.md`)
- **The Problem**: Raw 16 kHz audio waveforms contain complex acoustic noise. We needed deep self-supervised foundation representations to extract frame-level acoustic patterns.
- **What Was Done**:
  - Extracted 768-dimensional dense representations using pre-trained self-supervised foundation models: **HuBERT Base** (`facebook/hubert-base-ls960`) and **Emotion2vec+ Base** (`emotion2vec_plus_base`).
  - Designed the **Adaptive Emotion Purification (AEP)** baseline model (633K parameters) to test early stochastic variational bottlenecks and dynamic Gradient Reversal Layer (GRL) purification on HuBERT representations.

---

### Step 3: The Nuisance Entanglement Diagnostic (`2.5_phase_missing.md`)
- **The Problem**: Foundation speech representations entangle emotion with non-emotional "nuisances"—specifically static speaker vocal tract anatomy and dynamic spoken text content. We needed a scientific diagnostic to prove this entanglement.
- **What Was Done**:
  - Implemented a 5-fold `LogisticRegression` linear probing diagnostic evaluated across three distinct targets: **Emotion recovery**, **Speaker identity recovery**, and **Spoken text content recovery**.
  - Confirmed empirically that raw foundation features retain high speaker and content recoverability, proving the scientific necessity of building a dedicated factorized disentanglement architecture.

---

### Step 4: Proposed HEDER-Net Architecture Design (`4_HEDER-Net.md`)
- **The Problem**: How to build a dedicated neural network that factorizes frame sequences into pure emotional semantics while eliminating speaker identity and text content leakage.
- **What Was Done**:
  - Engineered **HEDER-Net** (Hierarchical Emotion Disentanglement with Dynamic-Static Emotion Refinement Network, 1.98M parameters).
  - Built a **Dual-Branch Feature Extractor**: `StableEmotionBranch` (static spectral cues via temporal attention pooling $\to \mathbf{z}_{static}$) + `DynamicEmotionBranch` (temporal inflection cues via BiLSTM and velocity difference pathway $\Delta \mathbf{h}_t \to \mathbf{z}_{dynamic}$).
  - Introduced **Cross-Level Agreement Gating** (fusing static and dynamic features into $\mathbf{z}_{shared}$) and a **Stochastic Variational Bottleneck** ($\mathbf{z}_{emotion}$) with KL penalties to purify emotion codes.
  - Added a parallel **Residual Nuisance Encoder** ($\mathbf{z}_{nuisance}$) and multi-task prediction heads (Emotion Head, Prototype Head, Reconstruction Head, and Adversarial Speaker & Content GRL Discriminators).
  - Optimized under an 8-term multi-task loss function and executed 5 component-level ablations (-stable, -dynamic, -agreement, -purification, -adversarial) to verify the necessity of every block.

---

### Step 5: Model Compression & Edge Deployment (`Versions.md`)
- **The Problem**: Deploying the 7.95 MB FP32 HEDER-Net on resource-constrained edge hardware (mobile devices, embedded speech microcontrollers) requires reducing memory storage and latency.
- **What Was Done**:
  - Applied **Tensor-Train (TT) Matrix Factorization** across 5 major dense layers, factorizing weight matrices into 3D tensor cores across swept ranks $R \in \{36, 32, 28, 24\}$.
  - Implemented **INT8 Dynamic Quantization** (`torch.qint8`) mapping 32-bit floating-point weights to 8-bit integers.
  - Constructed a 7-model benchmark suite (`HEDER_FP32`, `HEDER_TT36`, `HEDER_TT32`, `HEDER_TT28`, `HEDER_TT24`, `HEDER_TT24_INT8`, `HEDER-DQ-INT8`) evaluating model file size, CPU inference latency, throughput (samples/sec), and prediction agreement.
  - Selected **`HEDER-DQ-INT8`** as the Pareto-optimal edge deployment model (reducing file storage from 7.95 MB to **2.06 MB**, a **74.02% reduction**, with zero loss in classification accuracy).

---

### Step 6: Post-Hoc Explainability & Temporal Attribution (`xai.md`)
- **The Problem**: Ensuring HEDER-Net does not act as an uninterpretable "black box" by analyzing which speech frames drive its emotion decisions and verifying explanation faithfulness.
- **What Was Done**:
  - Applied **Gradient $\times$ Input** temporal feature attributions across all 1,728 unseen test sequence files.
  - Quantified temporal mass concentration (Top 10%, 20%, 30% cumulative attribution mass) and Shannon entropy across emotions (discovering focal attributions in high-arousal emotions like Happiness vs distributed attributions in passive emotions like Sadness).
  - Executed a **5,184-event Faithfulness Perturbation Diagnostic** (zero-masking top-attributed frames vs random baseline frames at 10%, 20%, 30% fractions) to prove attributions reflect true model decision mechanisms.
  - Constructed a 6×6 **Inter-Emotion Attribution Similarity Matrix** and selected representative case studies for qualitative auditing.

---

## Summary Flow of Research Milestones

| Order | Milestone Phase | Primary Action Taken | Key Outcome | Canonical File |
| :---: | :--- | :--- | :--- | :--- |
| **1** | Data Harmonization | Ingested CREMA-D & RAVDESS, filtered 6 emotions, 16 kHz resampling, 5-fold speaker-disjoint split | Built unified 8,498-sample dataset with 0.0% speaker leakage | [`1_Info.md`](file:///e:/Privates/Project-1/New/1_Info.md) |
| **2** | Feature Extraction & AEP | Extracted HuBERT & Emotion2vec+ features; built early AEP purification model | Frame feature manifests & baseline AEP purification setup | [`1_Info.md`](file:///e:/Privates/Project-1/New/1_Info.md) & [`2_AEP.md`](file:///e:/Privates/Project-1/New/2_AEP.md) |
| **3** | Entanglement Probing | Formulated 5-fold linear probes across Emotion, Speaker, and Content targets | Scientifically proved severe speaker & content entanglement in foundation features | [`2.5_phase_missing.md`](file:///e:/Privates/Project-1/New/2.5_phase_missing.md) |
| **4** | HEDER-Net Architecture | Designed multi-branch static-dynamic model with variational bottleneck & GRL adversaries | Purified emotion representations while suppressing speaker & content leakage | [`4_HEDER-Net.md`](file:///e:/Privates/Project-1/New/4_HEDER-Net.md) |
| **5** | Edge Model Compression | Applied Tensor-Train factorization and INT8 Dynamic Quantization across 7 variants | Created `HEDER-DQ-INT8` (2.06 MB, 74.02% size reduction, 0% accuracy loss) | [`Versions.md`](file:///e:/Privates/Project-1/New/Versions.md) |
| **6** | Post-Hoc Explainability | Computed Gradient×Input attributions, entropy, and 5,184 perturbation faithfulness tests | Verified temporal frame importance and confirmed high explanation faithfulness | [`xai.md`](file:///e:/Privates/Project-1/New/xai.md) |
