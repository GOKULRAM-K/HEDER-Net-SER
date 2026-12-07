# Neural Model Architectures: HEDER-Net and AEP

This document provides clean, publication-ready architectural flow diagrams with clear component text boxes, directional flow arrows, sub-module groupings, and layer specifications for the two primary disentanglement models developed in this project:

1. **HEDER-Net** (Hierarchical Emotion Disentanglement with Dynamic-Static Emotion Refinement Network) — *Phase 4 Proposed Architecture*
2. **AEP** (Adaptive Emotion Purification) — *Phase 2 Baseline Disentanglement Architecture*

---

## 1. HEDER-Net Architecture Diagram & Specification

### 1.1 High-Level Visual Flow Diagram

```
                               ┌─────────────────────────────────────────┐
                               │       INPUT SPEECH FRAME SEQUENCES      │
                               │   Frame Features: X [T × 768-D]         │
                               │   Attention Mask: M [T-length]          │
                               └────────────────────┬────────────────────┘
                                                    │
                 ┌──────────────────────────────────┴──────────────────────────────────┐
                 │                                                                     │
                 ▼                                                                     ▼
  ┌──────────────────────────────┐                                      ┌──────────────────────────────┐
  │    STABLE EMOTION BRANCH     │                                      │    DYNAMIC EMOTION BRANCH    │
  │ (Static Acoustic Cues)       │                                      │ (Temporal Transitions & Rate)│
  │                              │                                      │                              │
  │  ┌────────────────────────┐  │                                      │  ┌────────────────────────┐  │
  │  │ Linear Frame Projection│  │                                      │  │ Linear Frame Projection│  │
  │  │      768 → 256-D       │  │                                      │  │      768 → 256-D       │  │
  │  └───────────┬────────────┘  │                                      │  └───────────┬────────────┘  │
  │              │               │                                      │              │               │
  │              ▼               │                                      │              ▼               │
  │  ┌────────────────────────┐  │                                      │  ┌────────────────────────┐  │
  │  │   Temporal Attention   │  │                                      │  │ 2-Layer Bidirectional  │  │
  │  │     Weighted Pooling   │  │                                      │  │    LSTM Sequential Net │  │
  │  └───────────┬────────────┘  │                                      │  └───────────┬────────────┘  │
  │              │               │                                      │              │               │
  │              ▼               │                                      │              ▼               │
  │  ┌────────────────────────┐  │                                      │  ┌────────────────────────┐  │
  │  │ Static Feature Summary │  │                                      │  │ Velocity Difference Δh │  │
  │  │    z_static [128-D]    │  │                                      │  │  & Dynamic Max-Pooling │  │
  │  └───────────┬────────────┘  │                                      │  └───────────┬────────────┘  │
  └──────────────┼───────────────┘                                      │              │               │
                 │                                                      │              ▼               │
                 │                                                      │  ┌────────────────────────┐  │
                 │                                                      │  │ Dynamic Feature Summary│  │
                 │                                                      │  │   z_dynamic [128-D]    │  │
                 │                                                      │  └───────────┬────────────┘  │
                 │                                                      └──────────────┼───────────────┘
                 │                                                                     │
                 └──────────────────────────────────┬──────────────────────────────────┘
                                                    │
                                                    ▼
                               ┌─────────────────────────────────────────┐
                               │     CROSS-LEVEL AGREEMENT MODULE        │
                               │                                         │
                               │  ┌───────────────────────────────────┐  │
                               │  │ Adaptive Softmax Gating Network   │  │
                               │  └─────────────────┬─────────────────┘  │
                               │                    │                    │
                               │                    ▼                    │
                               │  ┌───────────────────────────────────┐  │
                               │  │ Static-Dynamic Vector Fusion Net  │  │
                               │  └─────────────────┬─────────────────┘  │
                               │                    │                    │
                               │                    ▼                    │
                               │         z_shared Code [128-D]           │
                               └────────────────────┬────────────────────┘
                                                    │
                 ┌──────────────────────────────────┴──────────────────────────────────┐
                 │                                                                     │
                 ▼                                                                     ▼
  ┌──────────────────────────────┐                                      ┌──────────────────────────────┐
  │   EMOTION PURIFICATION BOTTLENECK                            │      │   RESIDUAL NUISANCE ENCODER  │
  │ (Stochastic Information Filter)                              │      │ (Non-Emotional Acoustic Net) │
  │                              │                                      │                              │
  │  ┌────────────────────────┐  │                                      │  ┌────────────────────────┐  │
  │  │ Bottleneck Encoder MLP │  │                                      │  │ Frame Feature Encoder  │  │
  │  └───────────┬────────────┘  │                                      │  │      768 → 256 → 128    │  │
  │              │               │                                      │  └───────────┬────────────┘  │
  │              ▼               │                                      │              │               │
  │  ┌────────────────────────┐  │                                      │              ▼               │
  │  │ Mean (μ) & Log-Var(σ²) │  │                                      │  ┌────────────────────────┐  │
  │  │    Linear Predictors   │  │                                      │  │ Masked Temporal Mean   │  │
  │  └───────────┬────────────┘  │                                      │  │        Pooling         │  │
  │              │               │                                      │  └───────────┬────────────┘  │
  │              ▼               │                                      │              │               │
  │  ┌────────────────────────┐  │                                      │              ▼               │
  │  │ Stochastic Reparameter │  │                                      │  ┌────────────────────────┐  │
  │  │ Sampling z = μ + ε ⊙ σ │  │                                      │  │ Residual Nuisance Code │  │
  │  └───────────┬────────────┘  │                                      │  │    z_nuisance [128-D]   │  │
  │              │               │                                      │  └───────────┬────────────┘  │
  │              ▼               │                                      └──────────────┼───────────────┘
  │  ┌────────────────────────┐  │                                                     │
  │  │ Purified Emotion Code  │  │                                                     │
  │  │    z_emotion [128-D]   │  │                                                     │
  │  └───────────┬────────────┘  │                                                     │
  └──────────────┼───────────────┘                                                     │
                 │                                                                     │
       ┌─────────┼───────────────────────┬───────────────────────┐                     │
       │         │                       │                       │                     │
       ▼         ▼                       ▼                       ▼                     │
  ┌─────────┐ ┌─────────┐         ┌─────────────┐         ┌─────────────┐               │
  │ Emotion │ │Prototype│         │   Speaker   │         │   Content   │               │
  │ Predict │ │ Cosine  │         │  Adversary  │         │  Adversary  │               │
  │  Head   │ │ Head    │         │ (GRL Filter)│         │ (GRL Filter)│               │
  └────┬────┘ └────┬────┘         └──────┬──────┘         └──────┬──────┘               │
       │           │                     │                       │                     │
       ▼           ▼                     ▼                       ▼                     │
    6-Class     6-Class               Speaker ID              Sentence                 │
    Emotion    Prototypes             Suppressed              Prompts                  │
    Logits                                                    Suppressed               │
       │           │                     │                       │                     │
       └───────────┴─────────────────────┼───────────────────────┴─────────────────────┘
                                         │
                                         ▼
                       ┌───────────────────────────────────┐
                       │  CROSS-RECONSTRUCTION DECODER     │
                       │                                   │
                       │   z_emotion + z_nuisance [256-D]  │
                       │                 │                 │
                       │                 ▼                 │
                       │   Feature Decoder Network         │
                       │                 │                 │
                       │                 ▼                 │
                       │   Reconstructed Input Features    │
                       └───────────────────────────────────┘
```

---

### 1.2 Interactive Component Flow Diagram (Mermaid)

```mermaid
graph TD
    subgraph Inputs ["Input Audio Layer"]
        X["Input Speech Frames (T × 768-D)"]
        M["Attention Mask (T)"]
    end

    subgraph FeatureExtraction ["Dual-Branch Feature Extraction"]
        subgraph StaticBranch ["Static Acoustic Branch"]
            P1["Frame Projection (768 → 256)"]
            ATT["Temporal Attention Pooling"]
            ZS["Static Latent Code z_static (128-D)"]
            
            X --> P1 --> ATT --> ZS
            M --> ATT
        end

        subgraph DynamicBranch ["Dynamic Temporal Branch"]
            P2["Frame Projection (768 → 256)"]
            LSTM["2-Layer Bidirectional LSTM"]
            VEL["Frame Velocity Difference Pathway"]
            ZD["Dynamic Latent Code z_dynamic (128-D)"]
            
            X --> P2 --> LSTM --> VEL --> ZD
        end
    end

    subgraph Fusion ["Cross-Level Agreement Fusion"]
        GATE["Adaptive Softmax Gating Network"]
        ZSH["Shared Latent Representation z_shared (128-D)"]
        
        ZS --> GATE
        ZD --> GATE
        GATE --> ZSH
    end

    subgraph EmotionPurification ["Emotion Purification Bottleneck"]
        ENC["Encoder Linear Layer"]
        VAR["Mean (μ) & Variance (σ²) Predictors"]
        SAMP["Stochastic Gaussian Reparameterization Sampling"]
        ZE["Purified Emotion Latent Code z_emotion (128-D)"]
        
        ZSH --> ENC --> VAR --> SAMP --> ZE
    end

    subgraph NuisanceBranch ["Residual Nuisance Branch"]
        N_ENC["Nuisance Feature Encoder (768 → 256 → 128)"]
        N_POOL["Masked Temporal Mean Pooling"]
        ZN["Residual Nuisance Code z_nuisance (128-D)"]
        
        X --> N_ENC --> N_POOL --> ZN
        M --> N_POOL
    end

    subgraph PredictionHeads ["Multi-Task Prediction & Adversarial Suppression"]
        HEAD1["Emotion Classifier Head → 6 Emotion Predictions"]
        HEAD2["Prototype Head → 6 Class Prototypes (Temperature τ=0.07)"]
        GRL1["Gradient Reversal Layer (GRL) → Speaker Adversary (115 Speakers)"]
        GRL2["Gradient Reversal Layer (GRL) → Content Adversary (14 Prompts)"]
        
        ZE --> HEAD1
        ZE --> HEAD2
        ZE --> GRL1
        ZE --> GRL2
    end

    subgraph Reconstructor ["Cross-Feature Reconstruction Decoder"]
        DECODER["Decoder Network (z_emotion + z_nuisance → Reconstructed Features)"]
        
        ZE --> DECODER
        ZN --> DECODER
    end
```

---

### 1.3 HEDER-Net Module & Layer Technical Specifications

| Component Block | Internal Layer | Transformation / Operation | Input Shape | Output Shape | Parameters |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Stable Branch** | Frame Projection | `Linear(768, 256) + LayerNorm + GELU` | $(B, T, 768)$ | $(B, T, 256)$ | 197,120 |
| | Attention Network | `Linear(256, 128) + GELU + Linear(128, 1)` | $(B, T, 256)$ | $(B, T, 1)$ | 33,025 |
| | Output Layer | `Weighted Sum + Linear(256, 128) + LayerNorm` | $(B, 256)$ | $(B, 128)$ | 33,024 |
| **Dynamic Branch** | Frame Projection | `Linear(768, 256) + LayerNorm + GELU` | $(B, T, 768)$ | $(B, T, 256)$ | 197,120 |
| | Bi-LSTM Encoder | `2-Layer BiLSTM(hidden=128, dropout=0.5)` | $(B, T, 256)$ | $(B, T, 256)$ | 659,456 |
| | Velocity Pathway | `Difference Δh = h_t - h_t-1 + Max-Pool` | $(B, T, 256)$ | $(B, 256)$ | 0 |
| | Output Layer | `Linear(512, 128) + LayerNorm` | $(B, 512)$ | $(B, 128)$ | 65,792 |
| **Cross Agreement** | Gating Network | `Linear(256, 128) + GELU + Linear(128, 2)` | $(B, 256)$ | $(B, 2)$ | 33,154 |
| | Fusion Layer | `Linear(384, 128) + LayerNorm + GELU` | $(B, 384)$ | $(B, 128)$ | 49,408 |
| **Purification** | Bottleneck Encoder| `Linear(128, 128) + LayerNorm + GELU` | $(B, 128)$ | $(B, 128)$ | 16,640 |
| | Mean (μ) Head | `Linear(128, 128)` | $(B, 128)$ | $(B, 128)$ | 16,512 |
| | Log-Var (σ²) Head | `Linear(128, 128)` (Clamped $[-8, 8]$) | $(B, 128)$ | $(B, 128)$ | 16,512 |
| **Nuisance Encoder**| Encoder Network | `Linear(768, 256) + LN + GELU + Linear(256, 128)`| $(B, T, 768)$ | $(B, T, 128)$ | 229,760 |
| | Masked Mean Pool | `Masked Mean Pooling over valid frames` | $(B, T, 128)$ | $(B, 128)$ | 0 |
| **Task Heads** | Emotion Classifier | `Linear(128, 128) + LN + GELU + Linear(128, 6)` | $(B, 128)$ | $(B, 6)$ | 17,414 |
| | Prototype Head | `6 Prototypes (128-D) + Cosine Sim (τ=0.07)` | $(B, 128)$ | $(B, 6)$ | 768 |
| | Speaker Adversary | `GRL + Linear(128, 128) + GELU + Linear(128, 115)`| $(B, 128)$ | $(B, 115)$ | 31,347 |
| | Content Adversary | `GRL + Linear(128, 128) + GELU + Linear(128, 14)` | $(B, 128)$ | $(B, 14)$ | 18,318 |
| **Reconstructor** | Feature Decoder | `Linear(256, 256) + LayerNorm + Linear(256, 768)`| $(B, 256)$ | $(B, 768)$ | 197,440 |
| **Total Model** | — | **HEDER-Net Full Network Parameters** | — | — | **1,979,786** |

---

## 2. AEP (Adaptive Emotion Purification) Architecture Diagram & Specification

### 2.1 High-Level Visual Flow Diagram

```
                       ┌─────────────────────────────────────────┐
                       │     INPUT UTTERANCE FEATURE VECTOR      │
                       │     Mean-Pooled HuBERT Vector [768-D]    │
                       └────────────────────┬────────────────────┘
                                            │
                                            ▼
                       ┌─────────────────────────────────────────┐
                       │      DEEP FEATURE ENCODER MLP           │
                       │                                         │
                       │  ┌───────────────────────────────────┐  │
                       │  │ Layer 1: Linear(768 → 512)        │  │
                       │  │          LayerNorm + GELU         │  │
                       │  └─────────────────┬─────────────────┘  │
                       │                    │                    │
                       │                    ▼                    │
                       │  ┌───────────────────────────────────┐  │
                       │  │ Layer 2: Linear(512 → 256)        │  │
                       │  │          LayerNorm + GELU         │  │
                       │  └─────────────────┬─────────────────┘  │
                       └────────────────────┼────────────────────┘
                                            │
                                            ▼
                       ┌─────────────────────────────────────────┐
                       │    STOCHASTIC INFORMATION BOTTLENECK    │
                       │                                         │
                       │  ┌──────────────────┐ ┌──────────────┐  │
                       │  │ Mean (μ) Predict │ │Log-Var (σ²)  │  │
                       │  │  Linear(256→128) │ │Linear(256→128│  │
                       │  └────────┬─────────┘ └──────┬───────┘  │
                       │           │                  │          │
                       │           └────────┬─────────┘          │
                       │                    │                    │
                       │                    ▼                    │
                       │  ┌───────────────────────────────────┐  │
                       │  │ Reparameterization Sampling       │  │
                       │  │ z* = μ + ε ⊙ σ  (ε ~ N(0, I))     │  │
                       │  └─────────────────┬─────────────────┘  │
                       │                    │                    │
                       │                    ▼                    │
                       │      Stochastic Latent Code z* [128-D]  │
                       └────────────────────┬────────────────────┘
                                            │
           ┌────────────────────────────────┼────────────────────────────────┐
           │                                │                                │
           ▼                                ▼                                ▼
┌──────────────────────┐        ┌──────────────────────┐        ┌──────────────────────┐
│  PRIMARY EMOTION     │        │  SPEAKER ADVERSARY   │        │   CONTENT ADVERSARY  │
│  CLASSIFIER HEAD     │        │  PURIFICATION HEAD   │        │   PURIFICATION HEAD  │
│                      │        │                      │        │                      │
│ Linear(128 → 6)      │        │ Gradient Reversal    │        │ Gradient Reversal    │
│ Class Predictions    │        │ GRL(λ_s) Penalty     │        │ GRL(λ_c) Penalty     │
│                      │        │                      │        │                      │
│                      │        │ Linear(128 → 128)    │        │ Linear(128 → 64)     │
│                      │        │ GELU Activation      │        │ GELU Activation      │
│                      │        │ Linear(128 → 115)    │        │ Linear(64 → 14)      │
└──────────┬───────────┘        └──────────┬───────────┘        └──────────┬───────────┘
           │                               │                               │
           ▼                               ▼                               ▼
    6 Emotion Logits              115 Speaker Logits               14 Content Logits
           │                               │                               │
           └───────────────────────────────┼───────────────────────────────┘
                                           │
                                           ▼
                       ┌─────────────────────────────────────────┐
                       │ ADAPTIVE MULTI-CONSTRAINT CONTROLLER    │
                       │                                         │
                       │ Dynamically scales GRL penalties λ_s, λ_c│
                       │ to maximize emotion F1 while stripping  │
                       │ speaker identity & spoken content.      │
                       └─────────────────────────────────────────┘
```

---

### 2.2 Interactive Component Flow Diagram (Mermaid)

```mermaid
graph TD
    subgraph AudioInput ["Audio Representation Input"]
        H["Utterance Feature Vector H (768-D)"]
    end

    subgraph FeatureEncoder ["Deep Feature Compression Encoder"]
        L1["Dense Layer 1 (768 → 512 + LayerNorm + GELU)"]
        L2["Dense Layer 2 (512 → 256 + LayerNorm + GELU)"]
        
        H --> L1 --> L2
    end

    subgraph ReparameterizationBottleneck ["Stochastic Information Bottleneck"]
        MU["Mean Predictor μ (256 → 128)"]
        VAR["Log-Variance Predictor log σ² (256 → 128)"]
        SAMP["Reparameterization Sampling z* = μ + ε ⊙ σ"]
        ZSTAR["Stochastic Latent Code z* (128-D)"]
        
        L2 --> MU
        L2 --> VAR
        MU --> SAMP
        VAR --> SAMP
        SAMP --> ZSTAR
    end

    subgraph MultiTaskHeads ["Multi-Task Prediction & Purification Branches"]
        EMO["Emotion Classifier Head (Linear 128 → 6) → 6 Emotion Classes"]
        GRL_SPK["Gradient Reversal Layer GRL(λ_s) → Speaker Discriminator (128 → 115)"]
        GRL_CNT["Gradient Reversal Layer GRL(λ_c) → Content Discriminator (64 → 14)"]
        
        ZSTAR --> EMO
        ZSTAR --> GRL_SPK
        ZSTAR --> GRL_CNT
    end

    subgraph Controller ["Adaptive Penalty Controller"]
        CTRL["Adaptive Loss Controller (Balances Emotion CE, SupCon, IB & GRL Purification)"]
        
        EMO --> CTRL
        GRL_SPK --> CTRL
        GRL_CNT --> CTRL
    end
```

---

### 2.3 AEP Module & Layer Technical Specifications

| Sub-Module Name | Layer Name | Transformation / Function | Input Shape | Output Shape | Parameters |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Feature Encoder**| `encoder.dense1` | `Linear(768, 512) + LayerNorm(512) + GELU` | $(B, 768)$ | $(B, 512)$ | 394,240 |
| | `encoder.dense2` | `Linear(512, 256) + LayerNorm(256) + GELU` | $(B, 512)$ | $(B, 256)$ | 131,584 |
| **Bottleneck** | `fc_mu` | `Linear(256, 128)` | $(B, 256)$ | $(B, 128)$ | 32,896 |
| | `fc_logvar` | `Linear(256, 128)` (Clamped $[-8.0, 8.0]$) | $(B, 256)$ | $(B, 128)$ | 32,896 |
| | `sampling` | $\mathbf{z}^* = \boldsymbol{\mu} + \boldsymbol{\epsilon} \odot \exp(0.5 \log \boldsymbol{\sigma}^2)$ | $(B, 128)$ | $(B, 128)$ | 0 |
| **Task Heads** | `emotion_head` | `Linear(128, 6)` | $(B, 128)$ | $(B, 6)$ | 774 |
| | `speaker_adversary`| `GRL(λ_s) + Linear(128, 128) + GELU + Linear(128, 115)` | $(B, 128)$ | $(B, 115)$ | 31,347 |
| | `content_adversary`| `GRL(λ_c) + Linear(128, 64) + GELU + Linear(64, 14)` | $(B, 128)$ | $(B, 14)$ | 9,166 |
| **Total Model** | — | **AEP Full Network Parameters** | — | — | **633,671** |

---

## 3. High-Level Architectural Comparison Matrix

| Structural Attribute | Baseline AEP (Phase 2) | Proposed HEDER-Net (Phase 4) |
| :--- | :--- | :--- |
| **Input Feature Format** | Single Pooled Vector ($\mathbf{H} \in \mathbb{R}^{768}$) | Dynamic Frame Sequence Matrix ($\mathbf{X} \in \mathbb{R}^{T \times 768}$) |
| **Total Parameters** | 633,671 parameters (~0.63M) | 1,979,786 parameters (~1.98M) |
| **Feature Extraction Engine** | 2-Layer Dense MLP | Dual-Branch (Attention Static + BiLSTM Velocity Dynamic) |
| **Temporal Dynamic Modeling** | None (Pre-averaged input) | 2-Layer BiLSTM + Frame Velocity Difference ($\Delta \mathbf{h}_t$) |
| **Static-Dynamic Fusion** | N/A | Gated Cross-Level Agreement Module ($w_s \mathbf{z}_s + w_d \mathbf{z}_d$) |
| **Latent Space Structure** | Single stochastic vector ($\mathbf{z}^*$) | Disentangled Dual Codes ($\mathbf{z}_{emotion}$ & $\mathbf{z}_{nuisance}$) |
| **Residual Nuisance Pathway**| Implicit via GRL penalty | Parallel Explicit Nuisance Encoder ($\mathbf{z}_{nuisance} \in \mathbb{R}^{128}$) |
| **Reconstruction Decoder** | None | Cross-Feature Reconstructor ($\mathbf{z}_e + \mathbf{z}_n \to \hat{\mathbf{X}}$) |
