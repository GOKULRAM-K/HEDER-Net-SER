# Versions.ipynb — HEDER-Net Model Compression, Quantization & Efficient Deployment Study

## A. Document Identity and Scope
- **Source Notebook Filename**: `Versions.ipynb`
- **Research Phase**: Model Compression, Tensor-Train (TT) Matrix Factorization, INT8 Dynamic Quantization & Edge Deployment Benchmarking.
- **Primary Scientific Question**: Can `HEDER-Net` be compressed via Tensor-Train matrix factorization and INT8 Dynamic Quantization to reduce model storage footprint and RAM consumption while maintaining 100% of its disentanglement quality and unseen-speaker emotion classification accuracy?
- **Role in Pipeline**: Evaluates 7 deployment variants of `HEDER-Net` across parameter reduction ratio, serialized model size, accuracy, Macro-F1 retention, inference latency, throughput, prediction agreement, and memory footprint.
- **Upstream Dependencies**:
  - `phase_4/heder_checkpoints/heder_best.pt` (FP32 baseline checkpoint, SHA256 `2da78d302a3b3083c4a7e563bd134dffa0ed29930877b7006e6104f68629f2e6`)
  - `project/phase_3/features/hubert_base_ls960_feature_metadata.csv`
  - `project/phase_4/emotion/emotion2vec_plus_base_utterance_768d.npy`
  - `project/phase_4/emotion/frame_features/{00000..08497}.npy` (8,498 frame feature sequence files)
- **Downstream Consumers**: Edge deployment specifications, mobile/embedded speech runtime, journal manuscript efficiency and latency benchmark section.
- **Verification Status**: 100% verified directly from raw cell execution outputs in `Versions.ipynb` (cells 1–126) and exported artifacts under `Versions/`.

---

## B. Scientific Motivation and Objective
Deploying neural speech disentanglement architectures on resource-constrained edge devices (e.g., mobile devices, hearing aids, IoT smart speakers) requires compact storage and rapid real-time inference. 

`HEDER-Net` in FP32 format contains **1,979,786 parameters** occupying **7.95 MB** on disk. This notebook investigates two synergistic compression strategies:
1. **Tensor-Train (TT) Matrix Factorization**: Replacing high-parameter dense weight matrices $\mathbf{W} \in \mathbb{R}^{M \times N}$ with factorized 3D tensor cores $\mathcal{G}_1, \mathcal{G}_2, \mathcal{G}_3$.
2. **INT8 Dynamic Quantization (DQ)**: Quantizing weights dynamically at runtime from 32-bit floating-point (FP32) to 8-bit signed/unsigned integers (`torch.qint8`).
3. **Hybrid TT + INT8 DQ**: Combining rank-reduced TT factorization with INT8 quantization for ultra-compact storage.

---

## C. Dataset Composition and Evaluation Protocol
- **Evaluation Set**: The complete 1,728-sample unseen-speaker test set (Fold 4 of `StratifiedGroupKFold`, strict speaker-disjoint across 23 test speakers and 14 content prompts).
- **Data Loading**: Batch size $B = 128$ (14 batches total covering 1,728 test sequence files).
- **Benchmarking Setup**: Executed on host CPU (Intel 10-core processor) with 10 warmup runs followed by 30 timed benchmark iterations.

---

## D. Structural Audit & TT Layer Selection

### 1. Baseline FP32 Structural Audit
- **Total Trainable Parameters**: 1,979,786
- **FP32 Parameter Storage Memory**: 7,919,144 bytes ($\approx 7.552$ MiB in RAM, 7.949 MB serialized `.pt` file).
- **Sub-module Layer Breakdown**:
  - `stable_branch` (Projection: $768 \to 256$, Attention: $256 \to 128 \to 1$, Output: $256 \to 128$)
  - `dynamic_branch` (Projection: $768 \to 256$, 2-layer BiLSTM: hidden 128, Output: $512 \to 128$)
  - `agreement` (Gate: $256 \to 128 \to 2$, Fusion: $384 \to 128$)
  - `purification` (Encoder: $128 \to 128$, Mu: $128 \to 128$, LogVar: $128 \to 128$)
  - `nuisance_encoder` (Linear 1: $768 \to 256$, Linear 2: $256 \to 128$)
  - `reconstructor` (Linear 1: $256 \to 256$, Linear 2: $256 \to 768$)
  - Multi-task heads: `emotion_head`, `speaker_adversary`, `content_adversary`, `prototype_head`.

### 2. Five Candidate Dense Layers Selected for TT Factorization
Dense linear layers contain 1,184,394 parameters (59.82% of all model parameters). Five large weight matrices were targeted for TT decomposition:
1. `stable_branch.projection.0` ($256 \times 768$, 196,608 params $\to$ tensor shape $(4 \times 8 \times 8) \times (8 \times 8 \times 12)$)
2. `dynamic_branch.projection.0` ($256 \times 768$, 196,608 params)
3. `nuisance_encoder.network.0` ($256 \times 768$, 196,608 params)
4. `reconstructor.network.0` ($256 \times 256$, 65,536 params)
5. `reconstructor.network.3` ($768 \times 256$, 196,608 params)

Total candidate parameters factorized via TT: **853,760 parameters** (43.12% of baseline total).

---

## E. Mathematical Formulation of Factorization and Quantization

### 1. Tensor-Train (TT) Matrix Factorization
A weight matrix $\mathbf{W} \in \mathbb{R}^{M \times N}$ is reshaped into tensor modes $(m_1 \times m_2 \times m_3) \times (n_1 \times n_2 \times n_3)$ with $\prod m_k = M$ and $\prod n_k = N$.

Under TT decomposition with rank $r \in \{24, 28, 32, 36\}$, $\mathbf{W}$ is factorized into 3 core tensors $\mathbf{G}_1, \mathbf{G}_2, \mathbf{G}_3$:

$$\mathbf{W}(i_1 i_2 i_3, j_1 j_2 j_3) = \mathbf{G}_1[i_1, j_1] \, \mathbf{G}_2[i_2, j_2] \, \mathbf{G}_3[i_3, j_3]$$

where $\mathbf{G}_1 \in \mathbb{R}^{1 \times m_1 \times n_1 \times r}$, $\mathbf{G}_2 \in \mathbb{R}^{r \times m_2 \times n_2 \times r}$, and $\mathbf{G}_3 \in \mathbb{R}^{r \times m_3 \times n_3 \times 1}$.

Parameter count of factorized layer:

$$P_{\text{TT}} = (m_1 n_1 r) + (r^2 m_2 n_2) + (r m_3 n_3)$$

### 2. INT8 Dynamic Quantization Mechanics
Dynamic quantization maps FP32 weights $x \in [\min, \max]$ to 8-bit signed integers $q \in [-128, 127]$ at runtime:

$$q = \text{round}\left( \frac{x}{S} \right) + Z$$

where scale $S = \frac{\max - \min}{255}$ and zero-point $Z = \text{round}\left( -\frac{\min}{S} \right)$.

During forward inference, PyTorch `QuantizedLinear` modules compute matrix products directly in INT8 arithmetic using SIMD vector instructions, de-quantizing activations dynamically.

---

## F. Results: Master 7-Model Compression & Deployment Benchmark

Seven distinct model variants were benchmarked on the 1,728 test sample set (`Versions/HEDER_Final_7_Model_Benchmark.csv`):

| Model Variant | Conceptual Params | Param Reduction (%) | Model Size (MB) | Size Reduction (%) | Accuracy | Balanced Acc. | Macro-F1 | Weighted-F1 | Mean CPU Latency (ms) | Throughput (samples/s) | Prediction Agreement (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HEDER_FP32`** | 1,979,786 | 0.00% | 7.95 MB | 0.00% | 0.891782 | 0.893690 | **0.892673** | 0.891685 | 447.18 ms | 286.24 | 100.00% |
| **`HEDER_TT36`** | 1,662,346 | 16.03% | 6.69 MB | 15.88% | 0.891782 | 0.893815 | 0.892529 | 0.891412 | 1,894.61 ms | 67.56 | 99.88% |
| **`HEDER_TT32`** | 1,611,146 | 18.62% | 6.48 MB | 18.46% | 0.891782 | 0.893815 | 0.892508 | 0.891389 | 5,159.67 ms | 24.81 | 99.88% |
| **`HEDER_TT28`** | 1,515,914 | 23.43% | 6.10 MB | 23.25% | 0.888889 | 0.891009 | 0.889530 | 0.888318 | 4,710.51 ms | 27.17 | 99.54% |
| **`HEDER_TT24`** | 1,432,970 | 27.62% | 5.77 MB | 27.42% | 0.887153 | 0.889201 | 0.887454 | 0.886360 | 3,833.51 ms | 33.39 | 99.31% |
| **`HEDER_TT24_INT8`** | 1,432,970 | 27.62% | 2.24 MB | 71.79% | 0.887153 | 0.889201 | 0.887454 | 0.886360 | 4,548.95 ms | 28.14 | 100.00%* |
| **`HEDER-DQ-INT8`** | **1,979,786** | **0.00%** | **2.06 MB** | **74.02%** | **0.891782** | **0.893690** | **0.892673** | **0.891685** | **470.80 ms** | **271.88** | **100.00%** |

*\*Note: Prediction Agreement for `HEDER_TT24_INT8` is measured relative to unquantized `HEDER_TT24`.*

---

## G. Saved Checkpoint File Inventory & Checksum Verification

All compressed and quantized checkpoints were exported to `Versions/` with full SHA-256 integrity verification (`Versions/HEDER_Final_Deployment_Metadata.json`):

| Model Identifier | Exported Checkpoint Filename | Storage Size (Bytes) | Size (MB) | SHA-256 Checksum |
| :--- | :--- | :---: | :---: | :--- |
| **`HEDER_FP32`** | `HEDER_FP32.pt` | 7,949,045 | 7.58 MB | `3dc0d5e02dd4c06d6d9cbf9606a924cea55dfacc7a90613decf5fb7841a4d381` |
| **`HEDER_TT36`** | `HEDER_TT36.pt` | 6,686,582 | 6.38 MB | `0a88ed08ab9ca4175e3b6aba0d88d20cd1ef14905f8615d947968d0b527e7f46` |
| **`HEDER_TT32`** | `HEDER_TT32.pt` | 6,481,782 | 6.18 MB | `bc9e21b1740758144308545770a94dd676996f6634f25e814329cb512510142a` |
| **`HEDER_TT28`** | `HEDER_TT28.pt` | 6,100,854 | 5.82 MB | `d0b96047973b3216d5246552b7f09318f6a77d3d93c00f9a42e467385693d253` |
| **`HEDER_TT24`** | `HEDER_TT24.pt` | 5,769,078 | 5.50 MB | `2f59e0fb5fbbe547820167e3a85d541396053f2eb02b13576dcaf748273db56f` |
| **`HEDER_TT24_INT8`** | `HEDER_TT24_INT8.pt` | 2,243,413 | 2.14 MB | `ffd56fd53d30454169b0bd168ce202d4a69e84806067eef75c710cfceba990b8` |
| **`HEDER-DQ-INT8`** | `HEDER_DQ_INT8.pt` | **2,065,127** | **1.97 MB** | `ba365ebae978c88793393863abf0623007d7caaf1e53c9ea06864ca14607f8df` |

---

## H. Key Findings and Scientific Conclusions

1. **`HEDER-DQ-INT8` Is Pareto-Optimal for Edge Deployment**: INT8 Dynamic Quantization achieves a **74.02% reduction in file storage** (from 7.95 MB down to **2.06 MB**) with **0.000000% drop in accuracy or Macro-F1** (0.892673 Macro-F1, exactly matching FP32) and **100.00% prediction agreement** across all 1,728 unseen test utterances.
2. **Conceptual vs Physical Parameter Counting**: Dynamic INT8 quantization preserves all 1,979,786 conceptual parameters (storing weights in 8-bit integer precision), whereas Tensor-Train decomposition reduces the underlying mathematical degrees of freedom (down to 1,432,970 parameters for TT24).
3. **TT Runtime Latency Trade-off**: TT matrix factorization successfully reduces parameter storage by up to 27.62%, but introduces un-optimized Python tensor contraction loops that increase CPU latency compared to cuBLAS/MKL GEMM kernels. `HEDER-DQ-INT8` remains the fastest deployed candidate (470.80 ms total, 271.88 samples/sec).

---

## I. Artifacts and Exported Figures Inventory

- **Export Directory**: `Versions/`
- **Generated Figures**:
  - `Fig1_MacroF1_vs_Size.png`: Macro-F1 retention vs Serialized Model Size.
  - `Fig2_MacroF1_vs_Latency.png`: Macro-F1 vs CPU Inference Latency.
  - `Fig3_Size_Reduction_Bar.png`: Serialized storage reduction percentages.
  - `Fig4_Performance_Dumbbell.png`: Performance preservation dumbbell plot.
  - `Fig5_Latency_Throughput.png`: CPU inference throughput comparison.

---

## J. Source Traceability Matrix

| Claim or Metric | Source Notebook Cell / File | Supporting Exported Artifact | Verification Status |
| :--- | :--- | :--- | :--- |
| FP32 Model Checkpoint SHA-256 | Cell 9 | `heder_best.pt` | Verified |
| FP32 Test Macro-F1 = 0.892673 | Cell 108 | `HEDER_Final_7_Model_Benchmark.csv` | Verified |
| HEDER-DQ-INT8 Size = 2.06 MB (74.02% reduction) | Cell 109 | `HEDER_Final_7_Model_Benchmark.csv` | Verified |
| HEDER-DQ-INT8 Macro-F1 = 0.892673 (0.00% loss) | Cell 109 | `HEDER_Final_7_Model_Benchmark.csv` | Verified |
| HEDER-DQ-INT8 Prediction Agreement = 100.00% | Cell 105 | `HEDER_FP32_INT8_Integrity_Benchmark.csv` | Verified |
| TT-24 Parameters = 1,432,970 (27.62% reduction) | Cell 110 | `HEDER_Final_7_Model_Benchmark.csv` | Verified |
| TT-24 INT8 Hybrid Size = 2.24 MB (71.79% reduction) | Cell 110 | `HEDER_Final_Deployment_Metadata.json` | Verified |
| HEDER-DQ-INT8 Throughput = 271.88 samples/s | Cell 107 | `HEDER_Final_7_Model_Benchmark.csv` | Verified |
