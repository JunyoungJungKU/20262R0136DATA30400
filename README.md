# Which Product Are These Reviews About?

**DATA304 · Big Data Analysis · Fall 2026**

This repository implements a multi-stage review-to-product retrieval system. Given five reviews of the same unidentified product, the system returns ten distinct product IDs ranked by relevance from a catalog of 50,000 products.

**Final result:** Validation Recall@10 **0.64800** | Kaggle public Recall@10 **0.67398**.

The final submission can be reproduced using the archived ranking inputs and trained models. Both checkpoint-based inference and score replay were verified on the original SageMaker environment to produce a byte-identical copy of the submitted CSV.

## 1. Reproduce the final submission

### 1.1 Clone the repository and place the data

```bash
git clone https://github.com/JunyoungJungKU/20262R0136DATA30400.git
cd 20262R0136DATA30400
mkdir -p data
```

Use the original dataset files distributed with the assignment. Do not modify their contents or reorder their records. Place them in `data/`:

```text
data/
├── catalog.json            # 50,000 products
├── train_gold.json         # 20,000 labeled queries
├── test_queries.json       # 19,858 unlabeled queries
└── category_taxonomy.txt   # 500 category paths
```

The standalone reproduction script requires only `catalog.json` and `test_queries.json`. The training and analysis notebooks also use the other two files. The original dataset is not distributed through this repository or the artifact archive.

### 1.2 Download and extract the required artifacts

**[Download final model artifacts (Google Drive)](https://drive.google.com/file/d/1JDUrYws-oc6P-aoSm_xScpw5g-uehdsB/view?usp=sharing)**

- Filename: `final_artifacts_cross_encoder_top50_20261218_221606_101697.zip`
- Size: 1,085,111,483 bytes (approximately 1.09 GB)
- Access: anyone with the link can view the archive.
- Contents: the final H6 test ranking features and metadata, feature schema and fusion configuration, trained LambdaMART model, cross-encoder checkpoint and tokenizer, and archived raw test relevance scores.

Download the ZIP file into the repository root. If Google Drive cannot preview the archive because of its size, use its Download option. From the repository root, verify and extract the file:

```bash
ARCHIVE=final_artifacts_cross_encoder_top50_20261218_221606_101697.zip
printf '%s  %s\n' \
  '754463bd0d5f5089c91687ad7bacbb1782e16a30eec8d4d02ef718b616d0a325' \
  "$ARCHIVE" | sha256sum -c -
unzip "$ARCHIVE" -d .
```

The archive preserves repository-relative paths under `cache/`, `models/`, and `outputs/`. Extract it directly into the repository root, not into a separate nested directory. No manual changes to the source code or artifact paths are required.

`reproducibility/artifact_archive.json` records the archive fingerprint. `reproducibility/final_manifest.json` records the original input and individual artifact fingerprints and the final model configuration. The reproduction script checks the SHA-256 of every required input before running.

### 1.3 Set up the Python environment

The original experiments and exact reproduction checks used the following environment:

| Component | Version / setting |
|---|---|
| Platform | AWS SageMaker, Linux |
| GPU | NVIDIA L4 (approximately 22 GiB available device capacity) |
| Python | 3.10.20 |
| PyTorch | 2.10.0+cu128 |
| CUDA (PyTorch build) | 12.8 |
| Transformers | 5.20.2 |
| LightGBM | 4.6.0 |
| Cross-encoder precision | BF16 mixed precision |
| Random seed | 42 |

The full recorded package versions are in `reproducibility/environment.json` and `requirements-inference.txt`. For exact reproduction, use the recorded versions and a compatible NVIDIA driver and BF16-capable CUDA GPU.

**Option A — existing SageMaker PyTorch environment:**

```bash
source /home/ec2-user/anaconda3/etc/profile.d/conda.sh
conda activate pytorch
python -m pip install -r requirements-inference.txt
```

If the environment already contains all the recorded versions, package installation is unnecessary. Verify the active interpreter and libraries:

```bash
which python
python -c "import torch, transformers, lightgbm; print(torch.__version__, transformers.__version__, lightgbm.__version__); print('CUDA:', torch.cuda.is_available(), 'BF16:', torch.cuda.is_available() and torch.cuda.is_bf16_supported())"
```

**Option B — a new compatible Linux environment:**

```bash
conda create -n data304 python=3.10.20 -y
conda activate data304
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-inference.txt
```

This is a setup recipe for a new environment, not a separately validated fresh-install result. Match the versions recorded in `environment.json`. The archived cross-encoder and tokenizer are loaded locally during inference; no pretrained model download is needed for the standalone script.

### 1.4 Run the final model (recommended)

From the repository root, with the correct Python environment activated:

```bash
bash run.sh --mode infer
```

The script executes the following steps:

1. Verify the original dataset and all required artifact fingerprints.
2. Reconstruct the preprocessed catalog and review queries from the original JSON files.
3. Load the archived H6 candidate features and predict relevance with the trained LambdaMART model.
4. Rank the candidates and restore the trained BERT cross-encoder and its relevance head.
5. Compute cross-encoder scores for ranks 1–30 and 31–50 in two separate passes, preserving the original batching scheme.
6. Combine query-wise z-score-normalized LambdaMART and cross-encoder scores with equal weights, rerank the top 50, and export the top ten product IDs.
7. Compare the output CSV's SHA-256 with that of the original submission.

Output:

```text
outputs/reproduced/2022160310_final.csv
```

On the original NVIDIA L4, the two cross-encoder passes took 38 min 16 s and 25 min 44 s, respectively (64 minutes total for cross-encoder inference alone). Fingerprint checks, preprocessing, LambdaMART prediction, and CSV writing add further overhead. A CUDA GPU supporting BF16 is required for this mode.

### 1.5 Optional: verify the result without GPU inference

```bash
bash run.sh --mode replay --output outputs/reproduced/replay/2022160310_final.csv
```

Replay reconstructs the final ranking and CSV from the archived **raw relevance scores** using the same normalization and fusion functions. It does not copy the original CSV, but it also does not run either trained model. No GPU is required for replay, although the Python dependencies and all manifest-listed files are still required.

The script deliberately refuses to overwrite an existing output. For subsequent executions, choose a new path with `--output`, for example:

```bash
bash run.sh --mode infer --output outputs/reproduced/run2/2022160310_final.csv
```

### 1.6 Expected verification result

Both modes produced the following verification messages in the original SageMaker environment:

```text
All input and artifact fingerprints verified.
Exact CSV reproduction verified.
Historical public score for this identical CSV: 0.67398
```

The verified final submission SHA-256 is:

```text
49e8e82535a02144325b139e0fd9b3c759cc6ea065ca1cb1bf2099d2194b9988
```

The submission contains 19,858 data rows and 11 columns (`query_id`, `item_id_1`, ..., `item_id_10`), with ten distinct catalog item IDs per query and the original test query order.

If the script reports a fingerprint mismatch, check that the original data and the exact archive were used. If the output CSV differs from the archived submission, the script retains the generated file and reports an error. Check the GPU, package versions, precision, and input files before retrying. The historical Kaggle score must not be attributed to a different CSV.

**Scope of verification:** Both replay and checkpoint-based inference achieved exact CSV reproduction in the original SageMaker environment. The inference mode uses archived H6 retrieval candidates and features; it does not retrain BM25/BERT or rebuild the H6 pool from scratch. A fresh-clone execution on a different machine and bitwise-identical end-to-end retraining have not been verified.

## 2. Final model architecture

```text
Five reviews                              Product catalog
     │                                          │
     └──────────── Text preprocessing ───────────┘
                           │
            ┌──────────────┴──────────────┐
            │                             │
       Optimized BM25            Fine-tuned BERT bi-encoders
                                    L2 and L4 representations
            │                             │
            └──────────────┬──────────────┘
                           ▼
                  H6 hybrid candidate pool
                           │
                  Ranking feature extraction
                           │
                  Optimized LambdaMART
                           │
                  Top-50 candidate products
                           │
                  BERT cross-encoder scoring
                           │
                  Query-wise z-score fusion
                   0.5 LambdaMART + 0.5 CE
                           │
                    Final top-10 item IDs
```

| Component | Final configuration |
|---|---|
| BM25 | Binary query term weights, full metadata and title score fusion; k1 = 8, b = 1, title weight = 1 |
| Semantic retrieval | BERT-base-uncased bi-encoders: L2 hard-negative training and L4 review augmentation (original and shared-centered representations) |
| Candidate pool | H6_All: BM25, Dense, Dense_Shared, Hard_Dense; top 100 from each source, deduplicated union |
| LambdaMART | `C03_fraction_no_l2`, 38 features, 52 boosting iterations |
| Cross-encoder | Initialized from L4 Augmentation; top four Transformer layers and scalar relevance head trainable |
| Cross-encoder training | 15,186 query groups; one positive and three hard negatives per group; 60,744 pairs; one epoch; group-wise softmax ranking loss |
| Input length | 512 tokens: 320 review tokens (including inter-review separators), 189 product tokens, three pair-level special tokens |
| Final reranking | Top 50 LambdaMART candidates, equal-weight query-wise z-score score fusion |

The H6 candidate pool includes hard-negative retrieval even though the selected LambdaMART feature configuration removes a subset of L2-related features. The full feature definitions and selected feature indices are stored with the archived artifacts and model record.

Training uses a category-stratified 16,000/4,000 train-validation split and fixed seed 42. The experiments include contrastive fine-tuning, hard negative mining, adversarial domain alignment, review subset augmentation, consistency regularization, embedding post-processing, and supervised learning-to-rank. GRL and consistency loss were evaluated but not retained in the selected encoder; test pseudo-labeling and self-training were skipped because the predefined audit quality requirement was not satisfied.

## 3. Experimental results

Recall@10 measures the fraction of queries for which the correct product appears among the ten returned IDs.

| Method | Observed Kaggle public Recall@10 |
|---|---:|
| Optimized BM25 | 0.49652 |
| Optimized frozen BERT dense retrieval | 0.12579 |
| Supervised fine-tuned BERT | 0.45795 |
| Optimized fine-tuned BERT | 0.45865 |
| Weighted reciprocal rank fusion | 0.57750 |
| Normalized score fusion | 0.58938 |
| LambdaMART (R3) | 0.60590 |
| Optimized LambdaMART (C03) | 0.60590 |
| LambdaMART ensemble | 0.60519 |
| LambdaMART + cross-encoder (Top-30) | 0.66623 |
| **LambdaMART + cross-encoder (Top-50)** | **0.67398** |

These are historical scores observed on the public leaderboard, not scores newly measured after every notebook rerun. Some earlier submissions correspond to earlier experimental runs. The final score is linked to the exact verified CSV fingerprint above. The private leaderboard result is unknown.

Final validation results (4,000 labeled queries):

| Metric | Result |
|---|---:|
| H6 candidate coverage | 0.92675 |
| LambdaMART Top-50 coverage | 0.82325 |
| Recall@1 | 0.33325 |
| Recall@5 | 0.55300 |
| **Recall@10** | **0.64800** |
| Recall@50 | 0.82325 |
| Recall@100 | 0.89025 |
| NDCG@10 | 0.47993 |
| MRR@10 | 0.42742 |

The final public score improves upon optimized BM25 by 17.746 percentage points (approximately 35.74% relative improvement). The final error analysis found that 1,115 of the 1,408 unsuccessful validation queries still had the correct item in the initial H6 candidate pool, indicating that candidate selection and ranking remain major bottlenecks.

## 4. Repository structure

```text
20262R0136DATA30400/
├── README.md
├── .gitignore
├── run.sh
├── requirements-inference.txt
├── scripts/
│   └── reproduce_final.py
├── reproducibility/
│   ├── final_manifest.json
│   ├── environment.json
│   └── artifact_archive.json
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_bm25.ipynb
│   ├── 04_dense_retrieval.ipynb
│   └── 05_learning_to_rank.ipynb
├── figures/
├── data/                  # Original assignment files; supplied separately
├── cache/                 # Generated or restored intermediate artifacts
├── models/                # Generated or restored model checkpoints
└── outputs/               # Generated results and archived scores
```

Large artifacts, datasets, model checkpoints, generated outputs, and credentials are excluded from Git tracking. Use the original assignment dataset and the linked artifact archive for reproduction.

## 5. Experimental notebooks and retraining

The notebooks document the original experimental process. To investigate or regenerate the training pipeline, start in a separate working copy with the original four data files, the recorded Python packages, a CUDA-enabled GPU, and JupyterLab. Install JupyterLab if needed (`python -m pip install jupyterlab ipykernel`). Run the notebooks in the following order, with their working directory set to `notebooks/` and the matching Python kernel selected.

| Notebook | Purpose |
|---|---|
| `01_eda.ipynb` | Data integrity, missing values, category distribution, review lengths, and review-metadata overlap |
| `02_preprocessing.ipynb` | Text cleaning, product and query preparation, and stratified train-validation split |
| `03_bm25.ipynb` | Lexical retrieval baseline, BM25 optimization, candidate generation |
| `04_dense_retrieval.ipynb` | Frozen BERT retrieval, pooling and embedding optimization |
| `05_learning_to_rank.ipynb` | Contrastive fine-tuning, hard negatives, GRL, augmentation, consistency, pseudo-label quality evaluation, hybrid retrieval, LambdaMART, cross-encoder, and final evaluation |

The BERT initialization is `google-bert/bert-base-uncased` at revision `86b5e0934494bd15c9632b12f734a8a67f723594`. The notebooks may download this pretrained checkpoint if it is not cached. Subsequent fine-tuning uses the provided assignment data.

For retraining, use a separate working copy to preserve the fixed final manifest, archived checkpoints, and historical submission records. Review the notebook's package-installation and manually recorded Kaggle-score cells before rerunning; historical scores must not be assigned to regenerated artifacts. The standalone `run.sh --mode infer` workflow in Section 1 is the verified route for reproducing the final submission without rerunning the experimental notebooks.

## 6. Reproducibility and limitations

- Python, NumPy and PyTorch random seeds are fixed at 42; CUDA seeding, recorded mixed precision, and stable ranking tie-breaking are used to reduce numerical variability.
- The release manifest preserves model, feature, score, dataset and submission identities using SHA-256 checksums.
- Candidate generation and ranking discrimination are distinct limitations. The final H6 pool covers 92.675% of validation queries, but final Recall@10 is 64.800%.
- Category-dependent difficulty, review and metadata truncation, and repeated validation-based model selection may affect generalization. The measured association between review length and performance does not establish a causal effect of truncation.
- The exact reproduction checks were conducted on the original SageMaker environment; different hardware or dependency versions may produce numerical differences.

All review text should be handled locally in accordance with the assignment's data usage and privacy rules.
