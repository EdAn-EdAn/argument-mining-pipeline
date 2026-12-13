<p align="center">
  <img src="hero_banner.svg" alt="AM Workspace — Argument Mining Pipeline" width="100%" />
</p>

# AM Workspace // Argument Mining Pipeline

**AM Workspace** is a computational argument mining pipeline for segmenting natural language documents and classifying sentences as **Argumentative Claims** vs. **Contextual Non-Claims**. It pairs a 3-sentence sliding-window context representation with a fine-tuned **BERT-Tiny** (`google/bert_uncased_L-2_H-128_A-2`) CPU inference engine and benchmarks it against **1536-D Universal Sentence Encoder (USE v4)** baselines.

> **Repository Scope:** This public repository provides the sanitized pipeline interfaces, inference protocol schemas, benchmark artifacts, and visual documentation. Raw corpora, serialized model weights (`.keras`, `.safetensors`), and cached embedding pickles are withheld.

---

## Architecture & Context Window

<p align="center">
  <img src="architecture_diagram.svg" alt="Argument Mining Pipeline Architecture" width="100%" />
</p>

Instead of classifying sentences in isolation, every target sentence is evaluated inside a **3-sentence sliding window** (`[Prev | Target | Next]`):

- **Corpora & Leakage-Free Split**: Merges **AraucariaDB** (AIF parser with fuzzy matcher `SIMILARITY_THRESHOLD = 0.78`) and **AAEC v2.0** (persuasive student essays, brat annotations), split strictly at the **document level** into **8,230 training sentences** and **2,095 held-out test sentences**.
- **USE v4 Baselines (1536-D)**: Concatenates three 512-D Universal Sentence Encoder embeddings (`[prev_emb, target_emb, next_emb]`) with dynamic inverse-frequency class weights for **Logistic Regression** (`max_iter=1000`) and a **Keras MLP** (`Dense(64, relu)` → `Dropout(0.5)` → `Dense(1, sigmoid)`).
- **Fine-Tuned BERT-Tiny (v6)**: Formats each window as `"Prev: {prev_sent} | Target: {target_sent} | Next: {next_sent}"` (`max_length=128`) and fine-tunes `BertForSequenceClassification` (`2` layers, `128` hidden size, `2` attention heads, `30,522` vocab) for `4` epochs on CPU with `DataCollatorWithPadding`.
- **CPU Serving**: The Flask `/api/analyze` endpoint runs PyTorch on CPU without TensorFlow initialization lag, reducing memory consumption by **>80%**.

---

## Model Benchmarks & Evaluation

<p align="center">
  <img src="performance_metrics.svg" alt="Held-Out Test Evaluation Metrics" width="100%" />
</p>

All models were trained on **8,230** sentences and evaluated on **2,095** held-out test sentences (full structured data in [benchmark_summary.json](benchmark_summary.json)):

| Model Architecture | Claim Recall | Claim F1-Score | Overall Accuracy | CPU Inference Latency |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression (1536-D USE)** | 79% | 0.83 | 76% | ~10ms |
| **Keras Neural Network (1536-D USE)** | 82% | 0.84 | 77% | ~20ms |
| **Fine-Tuned BERT-Tiny (v6)** | **87%** | **0.84** | **77%** | ~50ms |

Fine-tuning the internal attention layers of BERT-Tiny yields the highest **Claim Recall (87%)** across all evaluated architectures.

---

## Walkthrough Video & Visual Artifacts

<p align="center">
  <a href="explainer_demo.mp4">
    <img src="explainer_preview.gif" alt="Watch 4:3 Architecture Explainer (click for full MP4 with audio)" width="85%" />
  </a>
</p>

- **Full Explainer Video**: Click the preview above or open [explainer_demo.mp4](explainer_demo.mp4) (`1280×960` 4:3 Ligne-Claire architecture walkthrough with audio).

| Artifact | Preview | Description |
| :--- | :---: | :--- |
| **Argumentation Structure** | <img src="model.png" alt="Argumentation Tree Structure" width="280" /> | Example Claim → Premise → Sub-claim → Evidence hierarchy (`model.png`). |
| **Document Claim Highlighting** | <img src="claim_example.png" alt="Claim Highlighting Example" width="320" /> | Green-highlighted argumentative claims extracted from running prose (`claim_example.png`). |
| **Legacy Imbalanced Baseline** | <img src="results.png" alt="Legacy Imbalanced Classification Report" width="280" /> | Early imbalanced Wikipedia baseline (`7,459` Not Claim vs. `226` Claim, `0.30` Claim F1) prior to AraucariaDB + AAEC merging (`results.png`). |

---

## Repository Files

| File | Purpose |
| :--- | :--- |
| [pipeline_interface.py](pipeline_interface.py) | Sanitized `ContextWindowSample`, `DocumentCorpusLoader`, and `ClaimClassifierProtocol` contracts |
| [inference_protocol.py](inference_protocol.py) | Sanitized `POST /api/analyze` request/response dataclasses and `InferenceEngineProtocol` |
| [benchmark_summary.json](benchmark_summary.json) | Machine-readable corpus statistics, hyperparameters, and evaluation metrics |
| [requirements.txt](requirements.txt) | Python dependencies (`numpy`, `scikit-learn`, `nltk`, `tensorflow`, `torch`, `transformers`, `flask`) |
| [hero_banner.svg](hero_banner.svg) | Project hero banner with sliding-window specimen |
| [architecture_diagram.svg](architecture_diagram.svg) | End-to-end pipeline architecture diagram |
| [performance_metrics.svg](performance_metrics.svg) | Held-out test set comparison chart |
| [explainer_demo.mp4](explainer_demo.mp4) | 720p30 Manim pipeline explainer video |
| [claim_example.png](claim_example.png) | Sample claim-highlighted article |
| [model.png](model.png) | Argumentation tree diagram |
| [results.png](results.png) | Legacy Wikipedia imbalanced baseline report |
| [LICENSE](LICENSE) | MIT License |

---

## References

1. **AraucariaDB**: Reed, C., & Rowe, G. (2004). Araucaria: Software for argument analysis, diagramming and representation. *International Journal on Artificial Intelligence Tools*, 13(04), 961–979.
2. **AAEC v2.0**: Stab, C., & Gurevych, I. (2017). Parsing argumentation structures in persuasive essays. *Computational Linguistics*, 43(3), 619–659.
3. **Universal Sentence Encoder**: Cer, D., et al. (2018). Universal sentence encoder. *arXiv preprint arXiv:1803.11175*.
