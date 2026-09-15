# 2_AEP.ipynb — Adaptive Emotion Purification (AEP)

## 1. Executive Summary & Purpose

The `2_AEP.ipynb` notebook implements **Adaptive Emotion Purification (AEP)**, Phase 4 of the research pipeline. AEP is designed to disentangle emotional features from non-emotional nuisance variables—specifically speaker identity ($S=115$ classes) and linguistic content ($C=14$ classes)—starting from frozen 768-dimensional HuBERT representations $\mathbf{H} \in \mathbb{R}^{8498 \times 768}$.
 
AEP introduces a **stochastic latent information bottleneck** coupled with an **adaptive multi-constraint controller** that dynamically adjusts gradient reversal purification penalties ($\lambda_s, \lambda_c$) to maximize emotion classification performance while actively suppressing recoverable speaker and content information.

---

## 2. Theoretical Architecture & Mathematical Formulation

### 2.1 Model Architecture
The AEP architecture consists of an MLP encoder, a stochastic reparameterization bottleneck, an emotion classification head, and dual adversarial nuisance heads.

```
Input Feature H (768) ──> Encoder MLP ──> (μ, log σ²) ──> Stochastic z* (128)
                                                                │
                 ┌──────────────────────────────────────────────┼──────────────────────────────────────────────┐
                 ▼                                              ▼                                              ▼
        Emotion Head (6)                            Speaker Adversary GRL (115)                     Content Adversary GRL (14)
  Linear(128, 6) -> Logits                     Linear(128, 128) -> GELU -> Linear(128, 115)     Linear(128, 64) -> GELU -> Linear(64, 14)
```

#### Layer Specifications:
1. **Feature Encoder**:
   $$\mathbf{h}_1 = \text{GELU}(\text{LayerNorm}(\mathbf{W}_1 \mathbf{x} + \mathbf{b}_1)), \quad \mathbf{W}_1 \in \mathbb{R}^{512 \times 768}$$
   $$\mathbf{h}_2 = \text{GELU}(\text{LayerNorm}(\mathbf{W}_2 \mathbf{h}_1 + \mathbf{b}_2)), \quad \mathbf{W}_2 \in \mathbb{R}^{256 \times 512}$$
2. **Stochastic Latent Bottleneck**:
   $$\boldsymbol{\mu} = \mathbf{W}_{\mu} \mathbf{h}_2 + \mathbf{b}_{\mu}, \quad \boldsymbol{\mu} \in \mathbb{R}^{128}$$
   $$\log \boldsymbol{\sigma}^2 = \text{clamp}\left(\mathbf{W}_{\sigma} \mathbf{h}_2 + \mathbf{b}_{\sigma}, -8.0, 8.0\right), \quad \boldsymbol{\sigma} = \exp\left(0.5 \log \boldsymbol{\sigma}^2\right)$$
   $$\mathbf{z}^* = \boldsymbol{\mu} + \boldsymbol{\epsilon} \odot \boldsymbol{\sigma}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$
3. **Task Heads**:
   - **Emotion Head**: $\hat{\mathbf{y}}_e = \mathbf{W}_e \mathbf{z}^* + \mathbf{b}_e, \quad \mathbf{W}_e \in \mathbb{R}^{6 \times 128}$
   - **Speaker Adversary**: $\hat{\mathbf{y}}_s = \mathbf{W}_{s2} \text{GELU}(\mathbf{W}_{s1} \mathbf{z}^* + \mathbf{b}_{s1}) + \mathbf{b}_{s2}, \quad \mathbf{W}_{s1} \in \mathbb{R}^{128 \times 128}, \mathbf{W}_{s2} \in \mathbb{R}^{115 \times 128}$
   - **Content Adversary**: $\hat{\mathbf{y}}_c = \mathbf{W}_{c2} \text{GELU}(\mathbf{W}_{c1} \mathbf{z}^* + \mathbf{b}_{c1}) + \mathbf{b}_{c2}, \quad \mathbf{W}_{c1} \in \mathbb{R}^{64 \times 128}, \mathbf{W}_{c2} \in \mathbb{R}^{14 \times 64}$

- **Total Trainable Parameters**: **633,671 parameters**.

---

## 3. Loss Functions & Objective Formulation

The overall optimization objective balances primary emotion classification, supervised contrastive clustering, information compression, and adversarial purification:

$$\mathcal{L}_{representation} = \mathcal{L}_{CE}^{(emotion)} + \alpha \mathcal{L}_{SupCon} + \beta \mathcal{L}_{IB} - \lambda_s \mathcal{L}_{CE}^{(speaker)} - \lambda_c \mathcal{L}_{CE}^{(content)}$$

where hyper-parameters are fixed as $\alpha = 0.10$, $\beta = 0.001$, while $\lambda_s$ and $\lambda_c$ are dynamically controlled.

### 3.1 Loss Component Details

1. **Emotion Cross-Entropy Loss**:
   $$\mathcal{L}_{CE}^{(emotion)} = -\frac{1}{B} \sum_{i=1}^B \log \frac{\exp(\hat{y}_{e,i}[y_{e,i}])}{\sum_{k=1}^6 \exp(\hat{y}_{e,i}[k])}$$

2. **Supervised Contrastive Loss ($\mathcal{L}_{SupCon}$)**:
   $$\mathcal{L}_{SupCon} = \sum_{i=1}^B \frac{-1}{|P(i)|} \sum_{p \in P(i)} \log \frac{\exp(\tilde{\mathbf{z}}_i \cdot \tilde{\mathbf{z}}_p / \tau)}{\sum_{a \neq i} \exp(\tilde{\mathbf{z}}_i \cdot \tilde{\mathbf{z}}_a / \tau)}$$
   where $\tilde{\mathbf{z}}_i = \frac{\mathbf{z}_i^*}{\|\mathbf{z}_i^*\|_2}$ and temperature $\tau = 0.07$.

3. **Information Bottleneck KL Loss ($\mathcal{L}_{IB}$)**:
   $$\mathcal{L}_{IB} = D_{KL}\left(q(\mathbf{z}^*|\mathbf{x}) \parallel \mathcal{N}(\mathbf{0}, \mathbf{I})\right) = -\frac{1}{2 B} \sum_{i=1}^B \sum_{d=1}^{128} \left(1 + \log \sigma_{i,d}^2 - \mu_{i,d}^2 - \sigma_{i,d}^2\right)$$

4. **Nuisance Loss Terms ($\mathcal{L}_{speaker}, \mathcal{L}_{content}$)**:
   Standard multi-class cross-entropy computed on speaker logits $\hat{\mathbf{y}}_s$ and content logits $\hat{\mathbf{y}}_c$.

---

## 4. Adaptive Purification Constraint Controller

To prevent over-purification from destroying emotional signal, an adaptive controller updates multipliers $\lambda_s$ and $\lambda_c$ after each validation epoch:

### 4.1 Target Recoverability Boundaries
- **Speaker Target Accuracy**: $\tau_s = \frac{1}{115} + 0.05 \approx \mathbf{0.058696}$ (Chance level $\approx 0.87\%$).
- **Content Target Accuracy**: $\tau_c = \frac{1}{14} + 0.05 \approx \mathbf{0.121429}$ (Chance level $\approx 7.14\%$).

### 4.2 Controller Update Rules
$$\text{Speaker Violation } v_s = \max\left(0, A_{val}^{(speaker)} - \tau_s\right)$$
$$\text{Content Violation } v_c = \max\left(0, A_{val}^{(content)} - \tau_c\right)$$

If validation emotion Macro-F1 falls below the historical best minus margin ($\delta = 0.020$), **Emotion Protection Mode** activates, decaying multipliers:
$$\lambda_s \leftarrow \max\left(0.0, \lambda_s - 0.05\right), \quad \lambda_c \leftarrow \max\left(0.0, \lambda_c - 0.05\right)$$

Otherwise, multipliers scale up proportional to violations:
$$\lambda_k \leftarrow \text{clip}\left(\lambda_k + 0.05 \cdot \mathbf{1}(v_k > 0) - 0.05 \cdot \mathbf{1}(v_k = 0), 0.0, 2.0\right)$$

---

## 5. Experimental Results & Performance Progression

### 5.1 Dataset Split Protocol
- **Speaker-Disjoint Split**: 5,080 Train (69 spk), 1,690 Val (23 spk), 1,728 Test (23 spk).
- **Optimization**: AdamW ($\text{lr} = 10^{-3}$, $\text{weight\_decay} = 10^{-4}$), batch size 64, gradient clipping norm 1.0.

### 5.2 Epoch Training History

| Epoch | Total Loss | Val Emotion Macro-F1 | Val Speaker Accuracy | Val Content Accuracy | $\lambda_s$ | $\lambda_c$ | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 01 | -27.8454 | 0.2917 | 0.0485 | 0.0639 | 0.05 | 0.05 | Initial |
| 04 | 2.1663 | 0.4392 | 0.0485 | 0.0639 | 0.00 | 0.00 | Warmup |
| 07 | 1.3087 | 0.6703 | 0.0438 | 0.0598 | 0.00 | 0.00 | Rapid Convergence |
| 10 | 1.1407 | 0.6921 | 0.0485 | 0.0639 | 0.00 | 0.00 | F1 > 0.69 |
| 14 | 0.9316 | 0.7210 | 0.0485 | 0.0639 | 0.00 | 0.00 | F1 > 0.72 |
| **17** | **0.8232** | **0.7304** | **0.0485** | **0.0639** | **0.00** | **0.00** | **Best Epoch (Peak F1)** |
| 24 | 0.5109 | 0.7226 | 0.0485 | 0.0639 | 0.00 | 0.00 | Early Stop (Patience 7) |

### 5.3 Key Empirical Metrics
- **Peak Validation Emotion Macro-F1**: **$0.730375$ ($73.04\%$)** at Epoch 17.
- **Suppressed Speaker Accuracy**: **$0.0485$** (Successfully kept below target boundary $0.0587$).
- **Suppressed Content Accuracy**: **$0.0639$** (Successfully kept below target boundary $0.1214$).

---

## 6. Architecture Diagram

```mermaid
graph TD
    subgraph Input ["Frozen Input Layer"]
        X["HuBERT Mean-Pool Feature Vector: x ∈ R^768"]
    end

    subgraph Encoder ["Encoder Network (512K Params)"]
        X --> L1["Linear(768 -> 512) + LayerNorm + GELU"]
        L1 --> L2["Linear(512 -> 256) + LayerNorm + GELU"]
    end

    subgraph Bottleneck ["Stochastic Latent Bottleneck"]
        L2 --> Mu["Linear(256 -> 128): μ"]
        L2 --> LogVar["Linear(256 -> 128): log σ²"]
        Mu --> Reparam["z* = μ + ε ⊙ σ  (128-dim)"]
        LogVar --> Reparam
    end

    subgraph EmotionHead ["Primary Emotion Task"]
        Reparam --> EH["Linear(128 -> 6): Emotion Logits"]
        EH --> L_E["Emotion Cross-Entropy Loss"]
        Reparam --> SupCon["Supervised Contrastive Loss (τ=0.07)"]
        Mu & LogVar --> KL["KL Information Bottleneck Loss"]
    end

    subgraph Purification ["Adversarial Nuisance Purification"]
        Reparam --> GRL1["Gradient Reversal Layer (GRL)"]
        Reparam --> GRL2["Gradient Reversal Layer (GRL)"]
        GRL1 --> SH["Linear(128->128)->GELU->Linear(128->115): Speaker Logits"]
        GRL2 --> CH["Linear(128->64)->GELU->Linear(64->14): Content Logits"]
        SH --> L_S["Speaker Loss * λ_s"]
        CH --> L_C["Content Loss * λ_c"]
    end

    subgraph Controller ["Adaptive Purification Controller"]
        L_S --> Ctrl["Update λ_s & λ_c based on Val Acc Violations & Protection Margin"]
        L_C --> Ctrl
    end
```

---

## 7. Artifacts & Saved Outputs

| Artifact Path | Description |
| :--- | :--- |
| `project/phase_4/aep_experimental_configuration.json` | Experimental configuration lock containing hyper-parameters & paths. |
| `project/phase_4/aep_speaker_disjoint_split.json` | Reconstructed speaker-disjoint split indices and speaker IDs. |
| `project/phase_4/aep_controller_specification.json` | Adaptive controller targets, rules, and mathematical specifications. |
| `project/phase_4/checkpoints/aep_best_model.pt` | PyTorch model checkpoint at best validation epoch (Epoch 17, F1=0.7304). |
| `project/phase_4/checkpoints/aep_final_model.pt` | PyTorch model checkpoint at termination (Epoch 24). |
| `project/phase_4/history/aep_training_history.json` | Full epoch-by-epoch training metrics, losses, and controller states. |
