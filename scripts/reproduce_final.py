#!/usr/bin/env python3
"""Reproduce final ranking using archived H6 test features and trained models.

Default: regenerate LambdaMART and cross-encoder scores, then export Top-10.
--mode replay: audit only; regenerate the CSV from archived raw relevance scores.
No external data, test labels, or network model downloads are required.
"""
import argparse
import hashlib
import html
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from tqdm.auto import tqdm
import lightgbm as lgb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METADATA_FIELDS = ["title", "store", "features", "description"]


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def clean_text(text):

    if text is None:
        return ""

    # Decode HTML entities
    text = html.unescape(text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    # Remove leading and trailing whitespace
    text = text.strip()

    return text


def prepare_product(row):

    product = {
        "item_id": row["item_id"]
    }

    # Clean individual metadata fields
    for field in METADATA_FIELDS:
        product[field] = clean_text(row[field])

    # Concatenate available metadata fields
    product["document_text"] = " ".join(
        product[field]
        for field in METADATA_FIELDS
        if product[field]
    )

    return product


def prepare_review(review):

    text = clean_text(review["text"])

    return {
        "text": text,
        "word_count": len(text.split()),    # for Length-based Reweighting & Log-length Weighting
        "helpful_vote": review["helpful_vote"],
        "rating": review["rating"],
        "timestamp": review["timestamp"],
        "verified_purchase": review["verified_purchase"]
    }


def prepare_query(row):

    reviews = [
        prepare_review(review)
        for review in row["reviews"]
    ]

    review_texts = [
        review["text"]
        for review in reviews
    ]

    query = {
        "query_id": row["query_id"],
        "reviews": reviews,
        "review_texts": review_texts,
        "query_text": " ".join(review_texts)
    }

    # Preserve labels when available
    if "item_id" in row:
        query["item_id"] = row["item_id"]

    if "category_path" in row:
        query["category_path"] = row["category_path"]

    return query


def calculate_file_sha256(
    path,
    chunk_size=8 * 1024**2
):

    digest = hashlib.sha256()

    with open(path, "rb") as f:

        while True:

            chunk = f.read(chunk_size)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def rank_lmart_predictions(
    dataset,
    predictions,
    top_k=100
):

    candidates = dataset["candidate_indices"]

    offsets = dataset["group_offsets"]

    n_queries = len(offsets) - 1

    predictions = np.asarray(
        predictions
    )

    assert predictions.shape == candidates.shape

    assert np.isfinite(predictions).all()

    assert np.all(
        dataset["group_sizes"] >= top_k
    )

    ranked_indices = np.empty(

        (n_queries, top_k),

        dtype=np.int32
    )

    ranked_scores = np.empty(

        (n_queries, top_k),

        dtype=np.float64
    )

    for i, (start, end) in enumerate(

        zip(
            offsets[:-1],
            offsets[1:]
        )
    ):

        group_candidates = candidates[
            start:end
        ]

        group_scores = predictions[
            start:end
        ]

        order = np.lexsort(

            (
                group_candidates,
                -group_scores
            )

        )[:top_k]

        ranked_indices[i] = (
            group_candidates[order]
        )

        ranked_scores[i] = (
            group_scores[order]
        )

    assert np.all(
        (ranked_indices >= 0)
        & (ranked_indices < len(catalog))
    )

    assert np.isfinite(
        ranked_scores
    ).all()

    assert np.all(

        np.diff(
            ranked_scores,
            axis=1
        ) <= 0
    )

    assert np.all(

        np.diff(
            np.sort(ranked_indices, axis=1),
            axis=1
        ) > 0
    )

    return {

        "candidate_indices": ranked_indices,

        "scores": ranked_scores
    }


def allocate_ce_review_tokens(
    review_token_ids,
    token_budget
):

    n_reviews = len(review_token_ids)

    # Reserve separators between individual reviews
    separator_count = n_reviews - 1

    available_budget = (
        token_budget - separator_count
    )

    assert available_budget >= 0

    lengths = np.asarray([
        len(ids)
        for ids in review_token_ids
    ])

    allocated = np.zeros(
        n_reviews,
        dtype=np.int32
    )

    remaining = available_budget

    # Redistribute unused token capacity across longer reviews
    while remaining > 0:

        active = np.flatnonzero(
            allocated < lengths
        )

        if len(active) == 0:
            break

        quota, remainder = divmod(
            remaining,
            len(active)
        )

        grants = np.full(
            len(active),
            quota,
            dtype=np.int32
        )

        grants[:remainder] += 1

        grants = np.minimum(
            grants,
            lengths[active] - allocated[active]
        )

        allocated[active] += grants

        remaining -= int(grants.sum())

    # Preserve the original review order
    query_ids_combined = []

    for i, ids in enumerate(review_token_ids):

        if i > 0:

            query_ids_combined.append(
                ce_tokenizer.sep_token_id
            )

        query_ids_combined.extend(
            ids[:allocated[i]]
        )

    assert len(query_ids_combined) <= token_budget

    return np.asarray(
        query_ids_combined,
        dtype=np.int32
    )


def prepare_ce_query_tokens(
    split,
    batch_size=128
):

    review_groups = [
        row["review_texts"]
        for row in DATASETS[split]
    ]

    query_tokens = []

    for start in tqdm(
        range(0, len(review_groups), batch_size),

        desc=f"CE query tokenization: {split}"
    ):

        batch_groups = review_groups[
            start:start + batch_size
        ]

        assert all(
            len(reviews) == 5
            for reviews in batch_groups
        )

        flat_reviews = [
            review

            for reviews in batch_groups

            for review in reviews
        ]

        tokenized = ce_tokenizer(
            flat_reviews,

            add_special_tokens=False,

            truncation=True,

            max_length=CE_CONFIG[
                "query_token_budget"
            ],

            return_attention_mask=False,

            return_token_type_ids=False
        )["input_ids"]

        for i in range(len(batch_groups)):

            individual_ids = tokenized[
                i * 5:(i + 1) * 5
            ]

            combined_ids = allocate_ce_review_tokens(
                individual_ids,

                CE_CONFIG["query_token_budget"]
            )

            query_tokens.append(
                combined_ids
            )

    assert len(query_tokens) == len(
        DATASETS[split]
    )

    return query_tokens


def prepare_ce_document_tokens(
    batch_size=512
):

    document_tokens = []

    for start in tqdm(
        range(0, len(documents), batch_size),

        desc="CE document tokenization"
    ):

        batch_documents = documents[
            start:start + batch_size
        ]

        tokenized = ce_tokenizer(

            batch_documents,

            add_special_tokens=False,

            truncation=True,

            max_length=CE_CONFIG[
                "document_token_budget"
            ],

            return_attention_mask=False,

            return_token_type_ids=False
        )["input_ids"]

        document_tokens.extend([

            np.asarray(
                ids,
                dtype=np.int32
            )

            for ids in tokenized
        ])

    assert len(document_tokens) == len(catalog)

    return document_tokens


def make_ce_batch(
    split,
    query_rows,
    product_indices
):

    query_rows = np.asarray(query_rows)

    product_indices = np.asarray(
        product_indices
    )

    assert query_rows.shape == (
        product_indices.shape
    )

    assert query_rows.ndim == 1

    assert np.all(
        (product_indices >= 0)
        & (product_indices < len(catalog))
    )

    query_sequences = [

        ce_query_tokens[split][int(row)]

        for row in query_rows
    ]

    document_sequences = [

        ce_document_tokens[int(index)]

        for index in product_indices
    ]

    sequence_lengths = [

        len(q) + len(d) + 3

        for q, d in zip(
            query_sequences,
            document_sequences
        )
    ]

    # Pad to a multiple of eight for efficient GPU computation
    padded_length = min(

        CE_CONFIG["max_length"],

        ((max(sequence_lengths) + 7) // 8) * 8
    )

    assert max(sequence_lengths) <= padded_length

    batch_size = len(query_rows)

    input_ids = np.full(
        (batch_size, padded_length),

        ce_tokenizer.pad_token_id,

        dtype=np.int64
    )

    attention_mask = np.zeros_like(
        input_ids
    )

    token_type_ids = np.zeros_like(
        input_ids
    )

    for i, (q, d) in enumerate(
        zip(query_sequences, document_sequences)
    ):

        query_end = len(q) + 2

        sequence_end = query_end + len(d) + 1

        input_ids[i, 0] = (
            ce_tokenizer.cls_token_id
        )

        input_ids[i, 1:1 + len(q)] = q

        input_ids[i, query_end - 1] = (
            ce_tokenizer.sep_token_id
        )

        input_ids[
            i,
            query_end:sequence_end - 1
        ] = d

        input_ids[i, sequence_end - 1] = (
            ce_tokenizer.sep_token_id
        )

        attention_mask[
            i, :sequence_end
        ] = 1

        token_type_ids[
            i, query_end:sequence_end
        ] = 1

    return {

        "input_ids": torch.from_numpy(
            input_ids
        ).to(DEVICE),

        "attention_mask": torch.from_numpy(
            attention_mask
        ).to(DEVICE),

        "token_type_ids": torch.from_numpy(
            token_type_ids
        ).to(DEVICE)
    }


class BertCrossEncoder(nn.Module):

    def __init__(
        self,
        checkpoint,
        trainable_layers=4,
        dropout=0.1
    ):

        super().__init__()

        self.encoder = AutoModel.from_pretrained(

            str(checkpoint),

            local_files_only=True,

            use_safetensors=True,

            add_pooling_layer=False
        )

        hidden_size = (
            self.encoder.config.hidden_size
        )

        num_layers = len(
            self.encoder.encoder.layer
        )

        assert (
            1 <= trainable_layers <= num_layers
        )

        # Freeze the pretrained encoder
        self.encoder.requires_grad_(False)

        # Unfreeze the selected upper Transformer layers
        for layer in self.encoder.encoder.layer[
            -trainable_layers:
        ]:

            layer.requires_grad_(True)

        self.dropout = nn.Dropout(
            dropout
        )

        self.relevance_head = nn.Linear(
            hidden_size,
            1
        )

        # Initialize the new relevance prediction head
        nn.init.normal_(
            self.relevance_head.weight,

            mean=0.0,

            std=self.encoder.config.initializer_range
        )

        nn.init.zeros_(
            self.relevance_head.bias
        )

    def forward(
        self,
        input_ids,
        attention_mask,
        token_type_ids
    ):

        outputs = self.encoder(

            input_ids=input_ids,

            attention_mask=attention_mask,

            token_type_ids=token_type_ids
        )

        cls_embedding = (
            outputs.last_hidden_state[:, 0, :]
        )

        relevance_scores = (
            self.relevance_head(
                self.dropout(cls_embedding)
            )
        )

        return relevance_scores.squeeze(-1)


@torch.inference_mode()
def predict_ce_candidates(
    ce_model,
    split,
    candidate_indices,
    batch_size=None
):

    if batch_size is None:
        batch_size = CE_CONFIG["inference_batch_size"]

    candidate_indices = np.asarray(
        candidate_indices
    )

    assert candidate_indices.ndim == 2

    n_queries, n_candidates = (
        candidate_indices.shape
    )

    assert n_queries == len(DATASETS[split])

    assert len(ce_query_tokens[split]) == n_queries

    assert np.all(
        (candidate_indices >= 0)
        & (candidate_indices < len(catalog))
    )

    flat_candidates = candidate_indices.reshape(-1)

    predictions = np.empty(
        len(flat_candidates),
        dtype=np.float32
    )

    ce_model.eval()

    for start in tqdm(
        range(0, len(flat_candidates), batch_size),
        desc=f"Cross-encoder inference: {split}"
    ):

        end = min(
            start + batch_size,
            len(flat_candidates)
        )

        flat_positions = np.arange(
            start,
            end
        )

        batch_query_rows = (
            flat_positions // n_candidates
        )

        batch_product_indices = (
            flat_candidates[start:end]
        )

        inputs = make_ce_batch(
            split,
            batch_query_rows,
            batch_product_indices
        )

        with torch.autocast(
            device_type="cuda",
            dtype=CE_AMP_DTYPE
        ):

            scores = ce_model(**inputs)

        predictions[start:end] = (
            scores.float().cpu().numpy()
        )

    assert np.isfinite(predictions).all()

    return predictions.reshape(
        n_queries,
        n_candidates
    )


def rerank_ce_prefix(
    reference_indices,
    reranking_scores,
    top_k
):

    reference_indices = np.asarray(
        reference_indices
    )

    reranking_scores = np.asarray(
        reranking_scores
    )

    assert top_k >= 10

    assert reference_indices.shape[1] >= top_k

    assert reranking_scores.shape == (
        len(reference_indices),
        top_k
    )

    assert np.isfinite(reranking_scores).all()

    prefix = reference_indices[:, :top_k]

    # Resolve score ties deterministically by catalog index
    order = np.lexsort(
        (
            prefix,
            -reranking_scores
        ),
        axis=1
    )

    reranked_prefix = np.take_along_axis(
        prefix,
        order,
        axis=1
    )

    final_indices = reference_indices.copy()

    final_indices[:, :top_k] = reranked_prefix

    # Verify that candidate identities are preserved
    assert np.array_equal(
        np.sort(final_indices, axis=1),
        np.sort(reference_indices, axis=1)
    )

    assert np.array_equal(
        final_indices[:, top_k:],
        reference_indices[:, top_k:]
    )

    return final_indices


def normalize_ce_scores(
    scores,
    method="minmax",
    epsilon=1e-8
):

    scores = np.asarray(
        scores,
        dtype=np.float64
    )

    assert scores.ndim == 2

    assert np.isfinite(scores).all()

    if method == "minmax":

        minimum = scores.min(
            axis=1,
            keepdims=True
        )

        maximum = scores.max(
            axis=1,
            keepdims=True
        )

        normalized = (
            scores - minimum
        ) / np.maximum(
            maximum - minimum,
            epsilon
        )

    elif method == "zscore":

        mean = scores.mean(
            axis=1,
            keepdims=True
        )

        std = scores.std(
            axis=1,
            keepdims=True
        )

        normalized = (
            scores - mean
        ) / np.maximum(
            std,
            epsilon
        )

    else:

        raise ValueError(
            f"Unknown normalization method: {method}"
        )

    assert np.isfinite(normalized).all()

    return normalized


def require_hash(path, expected):
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = calculate_file_sha256(path)
    if actual != expected:
        raise RuntimeError(f"SHA-256 mismatch: {path}")


def predict_lmart(dataset, record):
    booster = lgb.Booster(model_file=str(PROJECT_ROOT / record["model_path"]))
    columns = record["feature_indices"]
    assert [dataset["feature_names"][i] for i in columns] == record["feature_names"]
    assert booster.feature_name() == record["feature_names"]
    X = dataset["X"]
    predictions = np.empty(len(X), dtype=np.float64)
    for start in range(0, len(X), 100000):
        end = min(start + 100000, len(X))
        predictions[start:end] = booster.predict(
            X[start:end][:, columns],
            num_iteration=record["best_iteration"],
            num_threads=record["model_config"]["num_threads"],
        )
    assert np.isfinite(predictions).all()
    return predictions


def load_inputs(manifest):
    global catalog, documents, DATASETS
    # Use precisely the preprocessing rules of 02_preprocessing.ipynb.
    catalog = [prepare_product(row) for row in load_json(PROJECT_ROOT / "data/catalog.json")]
    test_set = [prepare_query(row) for row in load_json(PROJECT_ROOT / "data/test_queries.json")]
    DATASETS = {"test": test_set}
    documents = [row["document_text"] for row in catalog]
    item_ids = np.asarray([row["item_id"] for row in catalog], dtype=str)
    query_ids = np.asarray([row["query_id"] for row in test_set], dtype=str)
    assert len(item_ids) == manifest["catalog_size"] == len(np.unique(item_ids))
    assert len(query_ids) == manifest["test_size"] == len(np.unique(query_ids))
    assert all(len(row["review_texts"]) == 5 for row in test_set)
    return item_ids, query_ids


def load_test_features(manifest, query_ids):
    paths = manifest["ranking_inputs"]
    X = np.load(PROJECT_ROOT / paths["X"], mmap_mode="r", allow_pickle=False)
    with np.load(PROJECT_ROOT / paths["metadata"], allow_pickle=False) as saved:
        dataset = {name: saved[name] for name in saved.files}
    dataset["X"] = X
    dataset["feature_names"] = load_json(PROJECT_ROOT / paths["schema"])["feature_names"]
    assert "labels" not in dataset
    assert np.array_equal(dataset["query_ids"], query_ids)
    assert np.array_equal(dataset["query_rows"], np.arange(len(query_ids)))
    assert len(dataset["group_sizes"]) == len(query_ids)
    offsets = dataset["group_offsets"]
    assert offsets[0] == 0 and offsets[-1] == len(X)
    assert np.array_equal(np.diff(offsets), dataset["group_sizes"])
    assert np.all(dataset["group_sizes"] >= 100)
    assert X.shape == (len(dataset["candidate_indices"]), len(dataset["feature_names"]))
    assert np.all((dataset["candidate_indices"] >= 0) & (dataset["candidate_indices"] < len(catalog)))
    return dataset


def infer_scores(manifest, query_ids):
    global DEVICE, CE_CONFIG, CE_AMP_DTYPE, ce_tokenizer, ce_query_tokens, ce_document_tokens
    record = manifest["final_model"]
    CE_CONFIG = manifest["ce_training_config"]
    assert torch.cuda.is_available(), "CUDA GPU required for model inference."
    DEVICE = torch.device("cuda")
    seed = CE_CONFIG["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision(manifest["matmul_precision"])
    CE_AMP_DTYPE = getattr(torch, manifest["amp_dtype"])
    if CE_AMP_DTYPE == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("The original run used BF16; use a GPU supporting BF16.")

    dataset = load_test_features(manifest, query_ids)
    predictions = predict_lmart(dataset, record["reference_model_record"])
    reference = rank_lmart_predictions(dataset, predictions, top_k=100)
    del dataset, predictions

    k = record["candidate_size"]
    prefix = reference["candidate_indices"][:, :k]
    checkpoint = PROJECT_ROOT / record["checkpoint_path"]
    ce_tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True, use_fast=True)
    ce_model = BertCrossEncoder(checkpoint, CE_CONFIG["trainable_layers"], CE_CONFIG["dropout"]).to(DEVICE)
    ce_model.relevance_head.load_state_dict(torch.load(checkpoint / "relevance_head.pt", map_location=DEVICE, weights_only=True))
    ce_model.eval()
    ce_query_tokens = {"test": prepare_ce_query_tokens("test")}
    ce_document_tokens = prepare_ce_document_tokens()
    # Preserve the original two-pass batching (Top-30, then ranks 31–50).
    # Different batch compositions may change mixed-precision rounding.
    parent_k = manifest["parent_candidate_size"]
    assert 10 <= parent_k <= k <= 100
    parts = [predict_ce_candidates(ce_model, "test", prefix[:, :parent_k])]
    if k > parent_k:
        parts.append(predict_ce_candidates(ce_model, "test", prefix[:, parent_k:]))
    scores = np.concatenate(parts, axis=1)
    return reference["candidate_indices"], reference["scores"][:, :k], scores


def replay_scores(manifest, query_ids):
    # This is only a deterministic output-audit path, not model inference.
    path = PROJECT_ROOT / manifest["final_model"]["test_score_path"]
    with np.load(path, allow_pickle=False) as saved:
        assert np.array_equal(saved["query_ids"], query_ids)
        reference = saved["reference_indices"]
        lmart_scores = saved["lmart_scores"]
        ce_scores = saved["ce_scores"]
        assert np.array_equal(saved["candidate_indices"], reference[:, :ce_scores.shape[1]])
    return reference, lmart_scores, ce_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "reproducibility/final_manifest.json")
    parser.add_argument("--mode", choices=["infer", "replay"], default="infer")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs/reproduced/2022160310_final.csv")
    args = parser.parse_args()
    manifest = load_json(args.manifest)
    record = manifest["final_model"]
    for relative, expected in manifest["raw_inputs"].items():
        require_hash(PROJECT_ROOT / relative, expected["sha256"])
    for relative, expected in manifest["files"].items():
        require_hash(PROJECT_ROOT / relative, expected["sha256"])
    print("All input and artifact fingerprints verified.")
    item_ids, query_ids = load_inputs(manifest)
    if args.mode == "infer":
        reference, lmart_scores, ce_scores = infer_scores(manifest, query_ids)
    else:
        reference, lmart_scores, ce_scores = replay_scores(manifest, query_ids)
    k = record["candidate_size"]
    assert reference.shape == (len(query_ids), 100)
    assert lmart_scores.shape == ce_scores.shape == (len(query_ids), k)
    assert np.all((reference >= 0) & (reference < len(item_ids)))
    assert np.all(np.diff(np.sort(reference, axis=1), axis=1) > 0)
    assert np.isclose(record["lmart_weight"] + record["ce_weight"], 1.0)
    combined = (record["lmart_weight"] * normalize_ce_scores(lmart_scores, record["normalization"])
                + record["ce_weight"] * normalize_ce_scores(ce_scores, record["normalization"]))
    indices = rerank_ce_prefix(reference, combined, k)[:, :10]
    frame = pd.DataFrame(item_ids[indices], columns=[f"item_id_{i}" for i in range(1, 11)])
    frame.insert(0, "query_id", query_ids)
    assert frame.shape == (manifest["test_size"], 11)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"Choose a new --output path: {args.output}")
    frame.to_csv(args.output, index=False, encoding="utf-8")
    actual = calculate_file_sha256(args.output)
    print("Mode:", args.mode)
    print("Output:", args.output)
    print("SHA-256:", actual)
    if actual != record["submission_sha256"]:
        raise RuntimeError("CSV differs from the archived submission. Output retained; check GPU, dependencies and numerical precision. Do not attach the historical Kaggle score to this file.")
    print("Exact CSV reproduction verified.")
    print("Historical public score for this identical CSV:", record.get("kaggle_public_score"))


if __name__ == "__main__":
    main()
