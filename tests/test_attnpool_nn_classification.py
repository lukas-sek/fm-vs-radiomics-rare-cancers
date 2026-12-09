from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

EXPERIMENT_DIR = (
    Path(__file__).resolve().parents[1] / "experiments" / "nnFoundation"
)
sys.path.insert(0, str(EXPERIMENT_DIR))

import AttnPool_nn_classification as attnpool  # noqa: E402

NUM_TOKENS = 8
EMBED_DIM = 4
PATIENTS = [f"P{index}" for index in range(8)]
LABELS = {patient: index % 2 for index, patient in enumerate(PATIENTS)}


def _write_cache(directory: Path, augmentations: int, seed: int) -> None:
    """One lesion per patient; positives carry a strong signal in one token."""
    rng = np.random.default_rng(seed)
    rows = []
    tokens = []
    for patient in PATIENTS:
        for augmentation_id in range(augmentations + 1):
            crop = rng.normal(size=(NUM_TOKENS, EMBED_DIM)).astype(np.float32)
            if LABELS[patient]:
                crop[rng.integers(NUM_TOKENS), 0] += 8.0
            rows.append(
                {
                    "case_id": f"{patient}_lesion0",
                    "patient_id": patient,
                    "augmentation_id": augmentation_id,
                    "token_row": len(tokens),
                }
            )
            tokens.append(crop)
    directory.mkdir(parents=True)
    np.save(directory / "tokens_b0.npy", np.stack(tokens).astype(np.float16))
    pd.DataFrame(rows).to_csv(directory / "index.csv", index=False)


def _write_inputs(tmp_path: Path) -> dict[str, Path]:
    _write_cache(tmp_path / "orig", augmentations=0, seed=0)
    _write_cache(tmp_path / "aug", augmentations=3, seed=1)
    pinfo = tmp_path / "pinfo.csv"
    pd.DataFrame(
        {"Patient": PATIENTS, "Diagnosis": [LABELS[p] for p in PATIENTS]}
    ).to_csv(pinfo, index=False)
    splits = tmp_path / "splits.csv"
    pd.DataFrame(
        {
            "0_train": PATIENTS[:6],
            "0_test": PATIENTS[6:] + [None] * 4,
        }
    ).to_csv(splits, index=False)
    return {"pinfo": pinfo, "splits": splits}


def test_gated_attention_weights_sum_to_one() -> None:
    model = attnpool.GatedAttentionPooling(EMBED_DIM, hidden_dim=6, attn_dim=3)
    tokens = torch.randn(2, NUM_TOKENS, EMBED_DIM)

    logits, attention = model(tokens, return_attention=True)

    assert logits.shape == (2,)
    assert attention.shape == (2, NUM_TOKENS)
    torch.testing.assert_close(attention.sum(dim=1), torch.ones(2))


def test_channel_statistics_match_selected_rows(tmp_path: Path) -> None:
    _write_cache(tmp_path / "cache", augmentations=1, seed=0)
    cache = attnpool.TokenCache(tmp_path / "cache", block=0)
    rows = np.array([0, 3, 5])

    mean, std = attnpool.channel_statistics(cache, rows)

    selected = np.asarray(cache.tokens[rows], dtype=np.float64).reshape(-1, EMBED_DIM)
    np.testing.assert_allclose(mean, selected.mean(axis=0), rtol=1e-5)
    np.testing.assert_allclose(std, selected.std(axis=0), rtol=1e-4)


def test_cached_token_dataset_samples_token_subset(tmp_path: Path) -> None:
    _write_cache(tmp_path / "cache", augmentations=2, seed=0)
    cache = attnpool.TokenCache(tmp_path / "cache", block=0)
    frame = cache.index.assign(label=[LABELS[p] for p in cache.index["patient_id"]])
    groups = attnpool.group_lesion_rows(frame)
    dataset = attnpool.CachedTokenDataset(
        cache.tokens, groups, token_keep=0.5, generator=torch.Generator().manual_seed(0)
    )

    crop, label, weight = dataset[1]

    assert len(groups) == len(PATIENTS)
    assert all(rows.size == 3 for rows, _, _ in groups)
    assert crop.shape == (NUM_TOKENS // 2, EMBED_DIM)
    assert float(label) == LABELS[PATIENTS[1]]
    assert float(weight) == 1.0


def test_main_runs_one_split_end_to_end(tmp_path: Path, monkeypatch) -> None:
    paths = _write_inputs(tmp_path)
    output_dir = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "AttnPool_nn_classification.py",
            "--dataset", "Liver",
            "--token-block", "0",
            "--orig-token-dir", str(tmp_path / "orig"),
            "--aug-token-dir", str(tmp_path / "aug"),
            "--splits", str(paths["splits"]),
            "--pinfo", str(paths["pinfo"]),
            "--output-dir", str(output_dir),
            "--hidden-dim", "8",
            "--attn-dim", "4",
            "--epochs", "30",
            "--batch-size", "4",
            "--lr", "0.01",
            "--device", "cpu",
            "--save-attention",
        ],
    )

    attnpool.main()

    per_split = pd.read_csv(output_dir / "Liver_nnvit_attnpool_b0_cv_per_split.csv")
    predictions = pd.read_csv(
        output_dir / "Liver_nnvit_attnpool_b0_cv_patient_predictions.csv"
    )
    attention = np.load(output_dir / "Liver_nnvit_attnpool_b0_attention_split00.npz")
    assert per_split["n_test_patients"].tolist() == [2]
    assert per_split["auroc"].iloc[0] == 1.0
    assert sorted(predictions["patient_id"]) == ["P6", "P7"]
    assert attention["attention"].shape == (2, NUM_TOKENS)
    assert (output_dir / "Liver_nnvit_attnpool_b0_cv_summary.csv").is_file()
