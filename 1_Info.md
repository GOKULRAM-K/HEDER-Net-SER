# 1_Info.ipynb — Research Foundation, Environment Lock, Dataset Harmonization & Frozen SSL Feature Extraction

## A. Document Identity and Scope
- **Source Notebook Filename**: `1_Info.ipynb`
- **Research Phase**: Phase 1 (Environment Verification & Raw Ingestion Gate), Phase 2 (Six-Emotion Dataset Harmonization), Phase 3 Steps 1–6 (Information Diagnosis Setup & Frozen HuBERT Feature Extraction).
- **Primary Scientific Question**: How do we establish a deterministic research workspace, verify raw multimodal audio corpora without data mutation, harmonize disparate dataset label taxonomies into a unified 6-emotion ontology under zero-speaker-leakage constraints, and extract frozen self-supervised speech representations (`facebook/hubert-base-ls960`) for downstream disentanglement modeling?
- **Role in Project Pipeline**: Serves as the foundational ingestion, audit, dataset harmonization, experimental protocol declaration, and SSL feature extraction pipeline. It produces the master dataset metadata and frozen 768-dimensional utterance feature matrix consumed by all downstream modeling and probing notebooks.
- **Upstream Dependencies**:
  - Raw RAVDESS corpus (`E:\Privates\Project-1\New\RAVDESS`)
  - Raw CREMA-D corpus (`E:\Privates\Project-1\New\CREMA-D`)
  - Pretrained HuBERT Base model weights (`facebook/hubert-base-ls960` via Hugging Face Transformers)
- **Downstream Consumers**:
  - `2_AEP.ipynb` / `2_AEP.md` (AEP disentanglement model)
  - `2.5_phase_missing.ipynb` / `2.5_phase_missing.md` (Baseline linear probes and 4-way benchmark)
  - `3_emotion2vec_TAO_et_al.ipynb` / `3_emotion2vec_TAO_et_al.md` (TAO Hybrid probes)
  - `4_HEDER-Net.ipynb` / `4_HEDER-Net.md` (HEDER-Net architecture and training)
  - `Versions.ipynb` / `Versions.md` (Compression, quantization, and edge deployment)
  - `xai.ipynb` / `xai.md` (Explainable AI & attribution analysis)
- **Verification Status**: Fully verified from execution outputs of `1_Info.ipynb` cells 1 through 37.

---

## B. Scientific Motivation and Objective

Speech Emotion Recognition (SER) datasets exhibit severe variability in raw recording setups, sampling rates, sentence contents, speaker demographics, and emotion labeling taxonomies. To build a scientifically rigorous benchmark for disentangling emotion from speaker identity and spoken text content, the pipeline must enforce:
1. **Workspace and Environment Locking**: Verifying hardware, GPU, PyTorch, CUDA, and OS environment parameters to guarantee execution determinism.
2. **Raw Dataset Ingestion Gate**: Verifying raw file counts and total byte sizes without modifying original `.wav` source audio files.
3. **Six-Emotion Ontology Harmonization**: Mapping heterogeneous dataset labels into a unified six-emotion taxonomy:

$$\mathcal{E} = \{\text{anger (0)}, \text{disgust (1)}, \text{fear (2)}, \text{happiness (3)}, \text{sadness (4)}, \text{neutral (5)}\}$$

4. **Exclusion of Non-Shared Categories**: Removing non-overlapping emotion categories (e.g., RAVDESS `calm` and `surprise`) to prevent label misalignment across corpora.
5. **Speaker-Disjoint Cross-Validation Protocol**: Structuring 5-fold Stratified Group Cross-Validation (`StratifiedGroupKFold`) based on `speaker_id` to guarantee 0.0% speaker overlap between training, validation, and testing partitions.
6. **Frozen SSL Representation Extraction**: Extracting 768-dimensional frame-level and temporal mean-pooled utterance representations from frozen `facebook/hubert-base-ls960` to serve as the baseline input space for disentanglement models.

---

## C. Dataset and Data Provenance

### 1. Environment & System Audit Specifications (Cell 2 & Cell 3 Outputs)

| System Parameter | Verified Specification Value |
| :--- | :--- |
| **Project Working Root** | `E:\Privates\Project-1\New` (Verified Exists: True) |
| **Python Version** | `3.10.11` |
| **Python Executable Path** | `f:\Speech AI\.venv\Scripts\python.exe` |
| **Operating System** | `Windows-10-10.0.26200-SP0` |
| **CPU Architecture** | `Intel64 Family 6 Model 186 Stepping 2, GenuineIntel` |
| **CPU Core Topology** | 10 Physical Cores / 16 Logical Threads |
| **System RAM Allocation** | 23.64 GB Total / 8.05 GB Available |
| **Primary Storage Drive (`E:`)** | 234.12 GB Total / 159.99 GB Free Space |
| **PyTorch Version** | `2.11.0+cu130` |
| **CUDA Runtime Version** | `13.0` (CUDA Usable: `True`) |
| **GPU Hardware Model** | `NVIDIA GeForce RTX 5050 Laptop GPU` (Device Count: 1) |
| **GPU VRAM Capacity** | 7.96 GB Total VRAM |
| **CUDA Compute Capability** | SM 12.0 |

---

### 2. Raw Corpus Ingestion Audit (Cell 4, 5 & 6 Outputs)

Two benchmark speech emotion corpora are ingested in their original raw directory structures without modifying source `.wav` audio files:

1. **RAVDESS** (*Ryerson Audio-Visual Database of Emotional Speech and Song*):
   - **File Format**: 16-bit PCM WAV (48,000 Hz, stereo audio).
   - **Canonical File Count**: 1,440 speech recordings across 24 actors (12 male, 12 female).
   - **Total Raw Files Detected**: 2,880 total audio files (1.100 GB size across `Actor_01` through `Actor_24`).
   - **Filename Encoding Schema**: `modality-channel-emotion-intensity-statement-repetition-actor.wav` (7 dash-separated field tokens).
2. **CREMA-D** (*Crowd-sourced Emotional Multimodal Actors Dataset*):
   - **File Format**: 16-bit PCM WAV (16,000 Hz, mono audio).
   - **Canonical File Count**: 7,442 audio files (0.564 GB size under `CREMA-D/AudioWAV`).
   - **Filename Encoding Schema**: `speaker_statement_emotion_intensity.wav` (4 underscore-separated field tokens).
3. **Excluded Datasets at Configuration Gate**:
   - `SAVEE` (*Surrey Audio-Visual Expressed Emotion*) and `TESS` (*Toronto Emotional Speech Set*) were explicitly excluded at the configuration gate (`dataset_configuration.json`).

**Total Verified Raw Audio Inventory**: **10,322 `.wav` audio files** (1.664 GB total size).

---

### 3. Six-Emotion Ontology Harmonization & Mapping Rules (Cell 20, 21, 22, 23 Outputs)

#### A. CREMA-D Emotion Mapping
CREMA-D maps 1-to-1 to the 6-emotion taxonomy across 91 actors (48 male, 43 female) and 12 sentence prompts:

| CREMA-D Raw Code | Unified Emotion Name | Integer Class ID | Sample Count | Percentage |
| :---: | :---: | :---: | :---: | :---: |
| `ANG` | `anger` | 0 | 1,271 | 17.08% |
| `DIS` | `disgust` | 1 | 1,271 | 17.08% |
| `FEA` | `fear` | 2 | 1,271 | 17.08% |
| `HAP` | `happiness` | 3 | 1,271 | 17.08% |
| `NEU` | `neutral` | 5 | 1,087 | 14.61% |
| `SAD` | `sadness` | 4 | 1,271 | 17.08% |
| **CREMA-D Total** | — | — | **7,442** | **100.00%** |

- **CREMA-D Intensity Codes**: `HI` (High), `LO` (Low), `MD` (Medium), `X` (Unspecified), `XX` (Neutral).
- **CREMA-D Sentence Prompts (12 Content IDs)**: `DFA` ("Don't forget a jacket"), `IEO` ("I'm 11 years old"), `IOM` ("It's eleven o'clock"), `ITH` ("I think I have a fever"), `ITS` ("I'm totally satisfied"), `IWL` ("I'd like to leave"), `IWW` ("I wish I knew"), `MTI` ("Maybe tomorrow it will be fine"), `TAI` ("That is extremely unbelievable"), `TIE` ("That is funny"), `TSI` ("The sky is clear"), `WSI` ("We should go").

#### B. RAVDESS Emotion Mapping & Exclusion Rules
RAVDESS contains 8 emotion codes across 24 actors and 2 sentence prompts (`statement_01`: "Dogs are sitting by the door", `statement_02`: "Kids are talking by the door"):

| RAVDESS Code | Original Name | Unified Emotion | Class ID | Status | Sample Count |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `01` | Neutral | `neutral` | 5 | **Retained** | 96 |
| `02` | Calm | `calm` | — | **EXCLUDED** | **192** |
| `03` | Happy | `happiness` | 3 | **Retained** | 192 |
| `04` | Sad | `sadness` | 4 | **Retained** | 192 |
| `05` | Angry | `anger` | 0 | **Retained** | 192 |
| `06` | Fearful | `fear` | 2 | **Retained** | 192 |
| `07` | Disgust | `disgust` | 1 | **Retained** | 192 |
| `08` | Surprised | `surprise` | — | **EXCLUDED** | **192** |
| **RAVDESS Total** | — | — | — | — | **1,440** |

- **RAVDESS Exclusion Rationale**: `calm` (192 samples) and `surprise` (192 samples) do not have direct 1-to-1 counterparts in CREMA-D. To maintain strict multi-corpus cross-dataset evaluation validity, these **384 recordings are excluded** from the harmonized research dataset.
- **RAVDESS Harmonized Sub-total**: $1,440 - 384 = \mathbf{1,056}$ speech recordings.

---

### 4. Final Harmonized Dataset Composition (Cell 25 & 26 Outputs)

The harmonized research dataset contains exactly **8,498 speech utterances** across 115 distinct speakers and 14 sentence content prompts:

| Corpus Name | Anger (0) | Disgust (1) | Fear (2) | Happiness (3) | Sadness (4) | Neutral (5) | Total Utterances | Distinct Speakers | Content Prompts |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CREMA-D** | 1,271 | 1,271 | 1,271 | 1,271 | 1,271 | 1,087 | **7,442** | 91 | 12 |
| **RAVDESS** | 192 | 192 | 192 | 192 | 192 | 96 | **1,056** | 24 | 2 |
| **Combined Harmonized** | **1,463** | **1,463** | **1,463** | **1,463** | **1,463** | **1,183** | **8,498** | **115** | **14** |

---

## D. Preprocessing and Feature Extraction

### 1. Signal Processing Pipeline
For every audio file $i \in \{1, \dots, 8498\}$:
1. **PCM Ingestion**: Read raw 16-bit PCM WAV binary stream.
2. **Channel Downmixing**: If stereo ($C > 1$), convert to mono array via mean across channels:

$$x(t) = \frac{1}{C} \sum_{c=1}^C x_c(t)$$

3. **Amplitude Normalization**: Cast integer values to float32 scaled to $[-1.0, +1.0]$ by dividing by $32768.0$.
4. **Resampling to 16,000 Hz**: Audio resampled from original rate $f_s$ (e.g. 48 kHz for RAVDESS) to 16,000 Hz using 1D linear interpolation over target sample grid $t_{\text{target}}$:

$$x_{\text{16kHz}}(t_{\text{target}}) = \text{interp}\left(t_{\text{target}}, t_{\text{orig}}, x_{\text{orig}}\right), \quad t_{\text{target}} = \frac{k}{16000}, \, k \in \left\{0, \dots, \left\lfloor \frac{N \cdot 16000}{f_s} \right\rfloor - 1 \right\}$$

---

### 2. Frozen HuBERT Backbone Architecture & Feature Extraction (Cell 31, 34 & 35 Outputs)

- **Selected Backbone**: `facebook/hubert-base-ls960` (Hugging Face Transformers).
- **Architecture**: 12-layer Transformer Encoder preceded by a 7-layer 1D Temporal Convolutional Waveform Sub-sampler.
- **Model Parameter Count**: 94,371,712 parameters (~94.37M FP32 parameters, 0.35 GB weight memory).
- **Hidden Feature Dimension**: $D = 768$.
- **Transformer Encoder Layers**: 12 layers.
- **Frame Rate**: 50 Hz (1 frame every 20 ms of audio, sub-sampling stride of 320 samples at 16 kHz).
- **Extraction Protocol**:
  - Model set to `eval()` mode with gradient calculation disabled (`torch.inference_mode()`).
  - Forward pass extracts last hidden layer states $\mathbf{H}_i \in \mathbb{R}^{T_i \times 768}$.
  - Temporal mean-pooling aggregates frame sequence $\mathbf{H}_i$ into a static utterance embedding:

$$\mathbf{h}_i = \frac{1}{T_i} \sum_{t=1}^{T_i} \mathbf{H}_i(t) \quad \in \mathbb{R}^{768}$$

  - Full dataset feature matrix $\mathbf{X}_{\text{full}} \in \mathbb{R}^{8498 \times 768}$ saved to `project/phase_3/features/hubert_base_ls960_mean_pool.npy` as a 32-bit float NumPy matrix.
  - Aligned metadata table saved to `project/phase_3/features/hubert_base_ls960_feature_metadata.csv` with explicit `feature_row_index` mapping (0 to 8497).

---

## E. Pipeline Architecture Diagram

```mermaid
flowchart TD
    subgraph Phase1 ["Phase 1: Environment & Raw Ingestion Gate"]
        A1[Raw RAVDESS: 2,880 files] --> A3[Audio Inventory Audit]
        A2[Raw CREMA-D: 7,442 files] --> A3
        A3 --> A4{10,322 Audio Files Verified?}
        A4 -- Yes --> A5[Lock Environment: PyTorch 2.11 / CUDA 13.0 / RTX 5050]
        A5 --> A6[Save dataset_configuration.json]
    end

    subgraph Phase2 ["Phase 2: Six-Emotion Taxonomy Harmonization"]
        A6 --> B1[Parse Actor Metadata & Audio Headers]
        B1 --> B2[Map Raw Labels to 6 Core Emotions]
        B2 --> B3[Filter Excluded RAVDESS Categories: Calm & Surprise - 384 files]
        B3 --> B4[Save Master Harmonized CSV: 8,498 Utterances]
        B4 --> B5[Save Master Canonical CSV: 8,882 Utterances]
        B5 --> B6[Save phase_2_summary.json]
    end

    subgraph Phase3 ["Phase 3: Protocol Lock & Frozen SSL Extraction"]
        B6 --> C1[Load Mono PCM WAV @ 16kHz]
        C1 --> C2[HuBERT Base LS960 Model: 94.37M Frozen Params]
        C2 --> C3["Frame Representations: T_i × 768"]
        C3 --> C4[Temporal Mean Pooling]
        C4 --> C5["Utterance Matrix: (8498, 768) float32"]
        C5 --> C6[Lock 5-Fold StratifiedGroupKFold Speaker-Disjoint Split]
    end
```

---

## F. Mathematical Formulation

### 1. Unified Six-Emotion Categorical Softmax Mapping
Given discrete emotion label $y_i \in \mathcal{E}$, target class integer $c_i \in \{0, 1, 2, 3, 4, 5\}$ is assigned via:

$$c_i = \text{Map}(y_i) = \begin{cases} 
0 & \text{if } y_i \in \{\text{ANG}, \text{"05"}\} \quad (\text{Anger}) \\
1 & \text{if } y_i \in \{\text{DIS}, \text{"07"}\} \quad (\text{Disgust}) \\
2 & \text{if } y_i \in \{\text{FEA}, \text{"06"}\} \quad (\text{Fear}) \\
3 & \text{if } y_i \in \{\text{HAP}, \text{"03"}\} \quad (\text{Happiness}) \\
4 & \text{if } y_i \in \{\text{SAD}, \text{"04"}\} \quad (\text{Sadness}) \\
5 & \text{if } y_i \in \{\text{NEU}, \text{"01"}\} \quad (\text{Neutral}) \\
\text{NaN} & \text{if } y_i \in \{\text{"02"}, \text{"08"}\} \quad (\text{Calm, Surprise - Excluded})
\end{cases}$$

---

### 2. Frozen HuBERT Frame and Utterance Representation Extraction
Let $\mathbf{x}_i = [x(1), \dots, x(N_i)]^\top$ be the resampled 16 kHz audio array. The convolutional waveform encoder maps $\mathbf{x}_i$ to frame sequence $\mathbf{Z}_i = \text{ConvEncoder}(\mathbf{x}_i) \in \mathbb{R}^{T_i \times 512}$.

The 12-layer Transformer Encoder processes $\mathbf{Z}_i$ to yield final layer hidden states:

$$\mathbf{H}_i = \text{TransformerLayer}_{12}(\mathbf{Z}_i) \quad \in \mathbb{R}^{T_i \times 768}$$

Utterance-level mean pooling produces static feature vector $\mathbf{h}_i$:

$$\mathbf{h}_i = \frac{1}{T_i} \sum_{t=1}^{T_i} \mathbf{H}_i(t, :) \quad \in \mathbb{R}^{768}$$

The dataset representation matrix $\mathbf{X} \in \mathbb{R}^{8498 \times 768}$ is formed by stacking $\mathbf{h}_i$ for $i = 1, \dots, 8498$.

---

### 3. Speaker-Disjoint Group Stratification Criterion
Let $\mathbf{S} = [s_1, \dots, s_{8498}]^\top$ be the speaker ID assignment vector ($s_i \in \{1, \dots, 115\}$) and $\mathbf{C} = [c_1, \dots, c_{8498}]^\top$ be the emotion label vector ($c_i \in \{0, \dots, 5\}$).

`StratifiedGroupKFold(n_splits=5)` partitions sample indices $\{1, \dots, 8498\}$ into 5 disjoint fold subsets $\mathcal{F}_1, \dots, \mathcal{F}_5$ satisfying:

1. **Zero Speaker Overlap Constraint**:

$$\text{Speakers}(\mathcal{F}_j) \cap \text{Speakers}(\mathcal{F}_k) = \emptyset \quad \forall j \neq k$$

2. **Emotion Distribution Stratification Constraint**:

$$P(c_i = e \mid i \in \mathcal{F}_j) \approx P(c_i = e), \quad \forall e \in \{0, \dots, 5\}, \, j \in \{1, \dots, 5\}$$

---

## G. Training and Optimization Protocol

- **Backbone Model Mode**: Frozen (`ssl_model.eval()`, zero parameter gradient tracking).
- **Execution Memory Optimization**: Inference conducted under `torch.inference_mode()`.
- **Extraction Batch Size**: 2 utterances per batch with dynamic memmap checkpoint flushing (`hubert_base_ls960_extraction_checkpoint.npy`).

---

## H. Experimental Protocol and Speaker-Disjoint Split Structure (Cell 30 Output)

The locked benchmark protocol establishes 5-fold Stratified Group Cross-Validation (`StratifiedGroupKFold`) based on `speaker_id`:

- **Split Breakdown**:
  - **Train Folds (0, 1, 2)**: 5,080 utterances across 69 distinct speakers.
  - **Validation Fold (3)**: 1,690 utterances across 23 distinct speakers.
  - **Test Fold (4)**: 1,728 utterances across 23 distinct speakers.
- **Speaker Overlap**: Exactly **0.0%** across train, validation, and test partitions.
- **Utterance Distribution**:
  - CREMA-D Train = 4,450; Val = 1,480; Test = 1,512.
  - RAVDESS Train = 630; Val = 210; Test = 216.

---

## I. Results: Exact Numerical Ground Truth

### 1. Raw vs. Harmonized File Count Summary (Cell 6, 24, 25 & 28 Outputs)

| Metric | CREMA-D | RAVDESS | Combined Total |
| :--- | :---: | :---: | :---: |
| **Raw Ingested Audio Files** | 7,442 | 2,880 | **10,322** |
| **Canonical Audio Recordings** | 7,442 | 1,440 | **8,882** |
| **Excluded Emotion Recordings** | 0 | 384 | **384** |
| **Final Harmonized Research Recordings** | **7,442** | **1,056** | **8,498** |
| **Distinct Speakers** | 91 | 24 | **115** |
| **Content Sentence Prompts** | 12 | 2 | **14** |
| **Raw Disk Storage Size** | 0.564 GB | 1.100 GB | **1.664 GB** |

---

### 2. Emotion Class Breakdown Table (Cell 25 Output)

| Emotion Class Name | Class ID | CREMA-D Count | RAVDESS Count | Harmonized Total | Class Ratio (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Anger** | 0 | 1,271 | 192 | **1,463** | 17.22% |
| **Disgust** | 1 | 1,271 | 192 | **1,463** | 17.22% |
| **Fear** | 2 | 1,271 | 192 | **1,463** | 17.22% |
| **Happiness** | 3 | 1,271 | 192 | **1,463** | 17.22% |
| **Sadness** | 4 | 1,271 | 192 | **1,463** | 17.22% |
| **Neutral** | 5 | 1,087 | 96 | **1,183** | 13.92% |
| **Total** | — | **7,442** | **1,056** | **8,498** | **100.00%** |

---

### 3. Feature Extraction Output Specifications (Cell 35 Output)

| Feature Output Attribute | Exact Ground-Truth Value |
| :--- | :--- |
| **Feature Matrix Path** | `project/phase_3/features/hubert_base_ls960_mean_pool.npy` |
| **Matrix Dimension** | $(8498, 768)$ |
| **Data Type** | `float32` (32-bit floating point) |
| **File Byte Size** | 26,105,984 bytes ($\approx 24.89$ MB) |
| **Finite Values Audit** | `True` (0 NaN, 0 Inf values detected across $8498 \times 768 = 6,526,464$ elements) |
| **Sample Feature Mean** | $0.004646755$ |
| **Sample Feature Std** | $0.214707360$ |
| **Aligned Metadata Path** | `project/phase_3/features/hubert_base_ls960_feature_metadata.csv` (8,498 rows) |

---

## J. Result Interpretation and Scientific Claims

1. **Zero Data Loss Ingestion**: Ingestion audit confirmed 10,322 raw `.wav` audio files without altering source file structures or modifying raw audio headers.
2. **Taxonomy Consistency**: Excluding 384 unshared RAVDESS recordings (`calm` and `surprise`) eliminates class ambiguity and ensures a balanced 6-emotion ontology across multi-corpus experiments.
3. **Leakage-Free Partitioning**: `StratifiedGroupKFold` guarantees 0.0% speaker overlap between splits, establishing a true test of speaker-disjoint emotion generalization.

---

## K. Explainability and Representation Analysis

- Probe models operating on `hubert_base_ls960_mean_pool.npy` evaluate the raw, un-disentangled information content present in self-supervised Transformer speech representations prior to disentanglement learning.

---

## L. Figures and Tables Inventory

| Table / JSON Artifact | Purpose | Output Location | Verification |
| :--- | :--- | :--- | :--- |
| `dataset_configuration.json` | Phase 1 dataset detection & audio file counts | `project/metadata/` | Verified |
| `master_metadata_all_audio.csv` | Canonical raw metadata for all 8,882 audio files | `project/metadata/` | Verified |
| `master_metadata_harmonized.csv` | Master harmonized 8,498 utterance metadata table | `project/metadata/` | Verified |
| `phase_2_summary.json` | Ingestion & harmonization distribution summary | `project/metadata/` | Verified |
| `phase_3_initialization.json` | Phase 3 information diagnosis initialization state | `project/phase_3/metadata/` | Verified |
| `phase_3_experimental_protocol.json` | Locked experimental protocol parameters & split rules | `project/phase_3/metadata/` | Verified |
| `hubert_base_ls960_mean_pool.npy` | Utterance-level feature matrix $(8498, 768)$ | `project/phase_3/features/` | Verified |
| `hubert_base_ls960_feature_metadata.csv` | Row-aligned feature metadata mapping table | `project/phase_3/features/` | Verified |
| `hubert_base_ls960_extraction_config.json` | Extraction pipeline parameters and reuse policy | `project/phase_3/features/` | Verified |

---

## M. Artifacts and Reproducibility

- **Extraction Model**: `facebook/hubert-base-ls960`
- **PyTorch / CUDA**: PyTorch 2.11.0+cu130, CUDA 13.0, NVIDIA GeForce RTX 5050.
- **Reproducibility**: Run `1_Info.ipynb` cells 1 through 37 under Python 3.10.11 with `SEED=42`.

---

## N. Limitations, Errors, and Unresolved Questions

1. **Excluded RAVDESS Categories**: Excluding 384 `calm` and `surprise` recordings prevents evaluation of non-aroused positive and unexpected emotions in RAVDESS.
2. **Utterance-Level Pooling Loss**: Temporal mean-pooling over variable frame sequences ($\mathbf{H}_i \in \mathbb{R}^{T_i \times 768} \to \mathbf{h}_i \in \mathbb{R}^{768}$) removes frame-level prosodic dynamics, which is later addressed by HEDER-Net's dynamic frame sequence branch.

---

## O. Source Traceability

| Claim or Value | Source Notebook Section / Cell | Supporting Artifact | Verification Status |
| :--- | :--- | :--- | :--- |
| PyTorch `2.11.0+cu130`, CUDA `13.0`, RTX 5050 GPU | Cell 2 & Cell 3 | `1_Info.ipynb` Output | Verified |
| Raw Audio Files = 10,322 (1.664 GB) | Cell 6 | `dataset_configuration.json` | Verified |
| Canonical Audio Recordings = 8,882 | Cell 24 | `master_metadata_all_audio.csv` | Verified |
| Excluded RAVDESS Recordings = 384 (`calm`=192, `surprise`=192) | Cell 22 & Cell 25 | `phase_2_summary.json` | Verified |
| Harmonized Dataset Utterances = 8,498 | Cell 25 | `master_metadata_harmonized.csv` | Verified |
| Distinct Speakers = 115 (CREMA-D=91, RAVDESS=24) | Cell 25 | `phase_2_summary.json` | Verified |
| Content Prompts = 14 (CREMA-D=12, RAVDESS=2) | Cell 25 | `phase_2_summary.json` | Verified |
| Emotion Distribution (Anger=1463, Disgust=1463, Fear=1463, Happiness=1463, Sadness=1463, Neutral=1183) | Cell 25 & Cell 26 | `master_metadata_harmonized.csv` | Verified |
| 5-Fold StratifiedGroupKFold Split (Train=5080, Val=1690, Test=1728) | Cell 30 | `phase_3_experimental_protocol.json` | Verified |
| HuBERT Base LS960 Parameters = 94,371,712 | Cell 31 | `hubert_base_ls960_extraction_config.json` | Verified |
| Utterance Feature Matrix Shape = $(8498, 768)$ float32 | Cell 35 | `hubert_base_ls960_mean_pool.npy` | Verified |
