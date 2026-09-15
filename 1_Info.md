# 1_Info.ipynb — Research Foundation, Dataset Harmonization & Benchmark Setup

## 1. Executive Summary & Purpose

The `1_Info.ipynb` notebook establishes the fundamental research infrastructure, hardware environment verification, raw speech dataset inventory auditing, six-emotion taxonomy harmonization, and self-supervised learning (SSL) feature extraction strategy for the Speech Emotion Recognition (SER) disentanglement benchmark. 

It serves as **Phase 1 (Environment & Raw Dataset Verification)**, **Phase 2 (Six-Emotion Dataset Harmonization)**, and **Phase 3 Step 1–4 (Information Diagnosis & Frozen SSL Feature Extraction)** of the overall research pipeline.

---

## 2. Environment & Hardware Specifications

The research environment was verified to ensure deterministic execution, high-performance CUDA hardware acceleration, and sufficient system resources for large-scale audio processing:

| System Attribute | Verified Value / Specification |
| :--- | :--- |
| **Operating System** | Windows-10-10.0.26200-SP0 |
| **Python Version** | `3.10.11` |
| **PyTorch Version** | `2.11.0+cu130` |
| **CUDA Version** | `13.0` |
| **Primary GPU** | NVIDIA GeForce RTX 5050 Laptop GPU |
| **VRAM Available** | 7.96 GB |
| **Compute Capability** | SM 12.0 |
| **CPU Hardware** | Intel64 Family 6 Model 186 Stepping 2 (10 Physical / 16 Logical Cores) |
| **System RAM** | 23.64 GB Total / 8.05 GB Available |
| **Storage Allocation** | 234.12 GB Total / 159.99 GB Free on `E:` Drive |

---

## 3. Raw Datasets & Six-Emotion Harmonization Strategy

### 3.1 Raw Dataset Audit
Two benchmark speech emotion corpora are ingested in their raw state without altering original audio files:
1. **RAVDESS** (*Ryerson Audio-Visual Database of Emotional Speech and Song*): 2,880 total audio files (1,440 speech recordings across 24 actors: 12 male, 12 female).
2. **CREMA-D** (*Crowd-sourced Emotional Multimodal Actors Dataset*): 7,442 total audio files across 91 actors (48 male, 43 female) performing 12 sentence prompts.

Total raw audio inventory verified: **10,322 `.wav` audio files** (1.664 GB total size).

### 3.2 Six-Emotion Research Ontology Harmonization
To resolve taxonomy mismatches between datasets, a unified **Six-Emotion Ontology** is established:

$$\mathcal{E} = \{\text{anger (0)}, \text{disgust (1)}, \text{fear (2)}, \text{happiness (3)}, \text{sadness (4)}, \text{neutral (5)}\}$$

- **CREMA-D Mapping**:
  - `ANG` $\to$ `anger` (0) [1,271 samples]
  - `DIS` $\to$ `disgust` (1) [1,271 samples]
  - `FEA` $\to$ `fear` (2) [1,271 samples]
  - `HAP` $\to$ `happiness` (3) [1,271 samples]
  - `SAD` $\to$ `sadness` (4) [1,271 samples]
  - `NEU` $\to$ `neutral` (5) [1,087 samples]
- **RAVDESS Mapping**:
  - `05` $\to$ `anger` (0) [192 samples]
  - `07` $\to$ `disgust` (1) [192 samples]
  - `06` $\to$ `fear` (2) [192 samples]
  - `03` $\to$ `happiness` (3) [192 samples]
  - `04` $\to$ `sadness` (4) [192 samples]
  - `01` $\to$ `neutral` (5) [96 samples]
  - `02` (`calm`, 192 samples) & `08` (`surprise`, 192 samples) are **excluded** (total 384 excluded recordings) because they do not have direct 1-to-1 counterparts across both datasets.

### 3.3 Harmonized Dataset Composition
The final harmonized dataset contains exactly **8,498 speech utterances**:

| Dataset | Anger | Disgust | Fear | Happiness | Sadness | Neutral | Total Utterances | Speakers | Contents |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CREMA-D** | 1,271 | 1,271 | 1,271 | 1,271 | 1,271 | 1,087 | **7,442** | 91 | 12 |
| **RAVDESS** | 192 | 192 | 192 | 192 | 192 | 96 | **1,056** | 24 | 2 |
| **Total** | **1,463** | **1,463** | **1,463** | **1,463** | **1,463** | **1,183** | **8,498** | **115** | **14** |

---

## 4. Frozen Self-Supervised Learning (SSL) Feature Extraction

### 4.1 Backbone Architecture
The self-supervised speech representation backbone selected is **HuBERT Base** (`facebook/hubert-base-ls960`):
- **Architecture**: 12-layer Transformer Encoder with Convolutional Waveform Sub-sampling.
- **Parameters**: 94,371,712 parameters (~94.37M FP32 parameters, 0.35 GB weight memory).
- **Hidden Dimension**: $D = 768$.
- **Expected Sample Rate**: $16,000\text{ Hz}$.

### 4.2 Signal Processing & Pooling
For each audio file $i \in \{1, \dots, 8498\}$:
1. Loaded PCM WAV audio resampled to $16\text{ kHz}$ mono float32 array $x_i(t)$.
2. Forwarded through frozen HuBERT model to yield frame-level representations $\mathbf{H}_i \in \mathbb{R}^{T_i \times 768}$.
3. Mean-pooled along the temporal axis to produce static utterance-level representation:

$$\mathbf{h}_i = \frac{1}{T_i} \sum_{t=1}^{T_i} \mathbf{H}_i(t) \quad \in \mathbb{R}^{768}$$
 
4. Saved to `project/phase_3/features/hubert_base_ls960_mean_pool.npy` ($\mathbf{H}_{full} \in \mathbb{R}^{8498 \times 768}$).

---

## 5. Experimental Protocol & Speaker-Disjoint Partitioning

To strictly eliminate speaker leakage, an evaluation protocol based on **5-Fold Stratified Group Cross-Validation** (`StratifiedGroupKFold`) is defined:
- **Group Key**: `speaker_id` (115 total distinct speakers).
- **Stratification Target**: `emotion_id` (0 to 5).
- **Speaker Overlap**: Strictly **$0.0\%$** across train, validation, and test splits.
- **Split Breakdown**:
  - **Train Folds (0, 1, 2)**: 5,080 utterances across 69 speakers.
  - **Validation Fold (3)**: 1,690 utterances across 23 speakers.
  - **Test Fold (4)**: 1,728 utterances across 23 speakers.

---

## 6. Pipeline Architecture Diagram

```mermaid
flowchart TD
    subgraph Phase1 ["Phase 1: Environment & Raw Ingestion"]
        A1[Raw RAVDESS: 2,880 files] --> A3[Audio Inventory Verification]
        A2[Raw CREMA-D: 7,442 files] --> A3
        A3 --> A4{10,322 Audio Files Verified?}
        A4 -- Yes --> A5[Environment Lock: PyTorch 2.11 / CUDA 13 / RTX 5050]
    end

    subgraph Phase2 ["Phase 2: Taxonomy Harmonization"]
        A5 --> B1[Parse Actor Metadata]
        B1 --> B2[Map Raw Labels to 6 Core Emotions]
        B2 --> B3[Filter Excluded RAVDESS Emotions: Calm & Surprise - 384 files]
        B3 --> B4[Save Master Harmonized CSV: 8,498 Utterances]
    end

    subgraph Phase3 ["Phase 3: SSL Feature Extraction"]
        B4 --> C1[Load Audio @ 16kHz Mono]
        C1 --> C2[HuBERT Base LS960 Model: 94.37M Parameters]
        C2 --> C3[Frame Representations: T x 768]
        C3 --> C4[Temporal Mean Pooling]
        C4 --> C5["Utterance Matrix: (8498, 768)"]
        C5 --> C6[StratifiedGroupKFold Speaker-Disjoint Split]
    end
```

---

## 7. Artifacts & Outputs Generated

| Artifact Path | Format | Description |
| :--- | :--- | :--- |
| `project/metadata/dataset_configuration.json` | JSON | Initial Phase 1 dataset detection and audio file counts. |
| `project/metadata/master_metadata_all_audio.csv` | CSV | Canonical raw metadata for all 8,882 candidate audio files. |
| `project/metadata/master_metadata_harmonized.csv` | CSV | Master harmonized 8,498 utterance metadata table. |
| `project/metadata/phase_2_summary.json` | JSON | Summary statistics for speaker, emotion, and content distributions. |
| `project/phase_3/metadata/phase_3_initialization.json` | JSON | Phase 3 information diagnosis initialization state. |
| `project/phase_3/metadata/phase_3_experimental_protocol.json` | JSON | Locked experimental protocol parameters & split rules. |
| `project/phase_3/features/hubert_base_ls960_mean_pool.npy` | NumPy Binary | Utterance-level feature matrix of shape $(8498, 768)$. |
| `project/phase_3/features/hubert_base_ls960_feature_metadata.csv` | CSV | Aligned feature row metadata mapping each row index to utterance metadata. |
