"""Build FMCIB original-image CoM seed CSVs for WORC cohorts.

Seeds are physical-space centers of mass from LabelShapeStatisticsImageFilter
(GetCentroid). Image paths are written as absolute paths (on the SSH host:
``/home/lukas/data/worc/...``).

Example::

    python scripts/build_fmcib_original_csvs.py --all
    python scripts/build_fmcib_original_csvs.py --dataset Liver
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import SimpleITK as sitk

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
try:
    from build_fmcib_full_lesion_csvs import (  # noqa: E402
        DATASETS,
        EXPECTED_LESIONS,
        WORC_ROOT,
        discover_lesion_masks,
        get_centroid,
        load_pinfo,
        resolve_image_path,
        resolve_label,
    )
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Missing scripts/build_fmcib_full_lesion_csvs.py next to this file. "
        "SCP it to the same scripts/ directory on the SSH host.\n"
        f"Looked in: {_SCRIPTS_DIR}"
    ) from exc

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_CSV_ROOT = REPO_ROOT / "fmcib_CSVs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build FMCIB original CoM seed CSVs for WORC datasets."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--dataset",
        choices=DATASETS,
        help="Single dataset to build.",
    )
    group.add_argument(
        "--all",
        action="store_true",
        help="Build seed CSVs for all six WORC datasets.",
    )
    return parser.parse_args()


def build_rows(dataset: str) -> list[dict]:
    ds_root = WORC_ROOT / dataset
    if not ds_root.exists():
        raise FileNotFoundError(f"Missing dataset directory: {ds_root}")

    pinfo = load_pinfo(dataset)
    patient_dirs = sorted(p for p in ds_root.iterdir() if p.is_dir())
    rows: list[dict] = []

    for i, patient_dir in enumerate(patient_dirs, start=1):
        patient_id = patient_dir.name
        lesions = discover_lesion_masks(dataset, patient_dir)

        for lesion_id, mask_path, seg_source in lesions:
            image_path = resolve_image_path(patient_dir, lesion_id)
            if not image_path.exists():
                raise FileNotFoundError(f"Missing image: {image_path}")

            mask = sitk.ReadImage(str(mask_path))
            cx, cy, cz = get_centroid(mask)
            label = resolve_label(dataset, patient_id, lesion_id, pinfo)

            rows.append(
                {
                    "patient_id": patient_id,
                    "lesion_id": lesion_id,
                    "image_path": image_path.resolve().as_posix(),
                    "coordX": cx,
                    "coordY": cy,
                    "coordZ": cz,
                    "label": int(label),
                    "mask_source": seg_source if seg_source is not None else "",
                }
            )

        if i % 25 == 0 or i == len(patient_dirs):
            print(f"  {dataset}: {i}/{len(patient_dirs)} patients")

    return rows


def build_dataset(dataset: str) -> Path:
    print(f"Building {dataset} original-image CoM CSV...")
    rows = build_rows(dataset)
    df = pd.DataFrame(rows)

    expected = EXPECTED_LESIONS[dataset]
    if len(df) != expected:
        raise SystemExit(f"{dataset}: expected {expected} lesions, got {len(df)}")

    missing = [p for p in df["image_path"] if not Path(p).is_file()]
    if missing:
        raise SystemExit(
            f"{dataset}: missing {len(missing)} image paths (e.g. {missing[0]})"
        )

    out_csv = OUT_CSV_ROOT / f"fmcib_original_{dataset}.csv"
    OUT_CSV_ROOT.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Wrote {len(df)} rows -> {out_csv}")
    return out_csv


def main() -> None:
    args = parse_args()
    datasets = DATASETS if args.all else (args.dataset,)
    for dataset in datasets:
        build_dataset(dataset)


if __name__ == "__main__":
    main()
