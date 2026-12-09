"""Cache frozen COMET whole-scan MIL bags (median depth, lesion-aware window).

Reuses the parent UMedPT encoder + squeezer path. Loads full WORC volumes,
sets ``bag_size = median(scan depths)``, selects a contiguous lesion-covering
window, then **pre-crops Z to that window** (plus a small margin) and optionally
downsamples in-plane before 3D augs so extraction stays tractable. Encodes the
window to 512-d tokens and zero-pads to ``bag_size``.

Example:
    python experiments/COMET/MIL/feature_extraction.py --dataset Liver --num-augmentations 10
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import warnings
import zlib
from pathlib import Path

os.environ.setdefault("MMM_LICENSE_ACCEPTED", "i accept")
os.environ.setdefault("LOGFIRE_IGNORE_NO_CONFIG", "1")

import monai.transforms as monai_transforms
import pandas as pd
import torch
from monai.utils import set_determinism
from mmm.api.M3Model import DEFAULT_MODEL, M3_MODELS, M3Model
from mmm.transforms import RandomApply
from mmm.volume3d import Tomo3DProcessor

MIL_DIR = Path(__file__).resolve().parent
COMET_DIR = MIL_DIR.parent
REPO_ROOT = COMET_DIR.parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
# Parent COMET + scripts only. Do not put MIL_DIR on sys.path: both packages
# ship ``preprocess.py``, and repeated insert(0, ...) would shadow the MIL one.
for path in (SCRIPTS_DIR, COMET_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    # Register before exec so dataclasses / typing resolve ``cls.__module__``.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


from build_nnFoundation_lesion_patches import (  # noqa: E402
    DATASETS,
    WORC_ROOT,
    discover_lesion_masks,
    load_pinfo,
    resolve_image_path,
    resolve_label,
)
from prepare_worc_nnunet_dataset import safe_identifier  # noqa: E402

# Load by path so MIL preprocess is never confused with COMET/preprocess.py.
_mil_preprocess = _load_module("comet_mil_preprocess", MIL_DIR / "preprocess.py")
compute_bag_size = _mil_preprocess.compute_bag_size
crop_volume_z = _mil_preprocess.crop_volume_z
downsample_volume_xy = _mil_preprocess.downsample_volume_xy
expand_z_window = _mil_preprocess.expand_z_window
image_depth = _mil_preprocess.image_depth
lesion_z_extent = _mil_preprocess.lesion_z_extent
pack_bag_tokens = _mil_preprocess.pack_bag_tokens
select_bag_window = _mil_preprocess.select_bag_window
window_rgb_stack = _mil_preprocess.window_rgb_stack

_comet_preprocess = _load_module("comet_worc_preprocess", COMET_DIR / "preprocess.py")
load_worc_volume = _comet_preprocess.load_worc_volume

DEFAULT_ARCHIVE = REPO_ROOT / "data" / "comet" / DEFAULT_MODEL
DEFAULT_CACHE_ROOT = REPO_ROOT / "data" / "comet" / "cache"
DEFAULT_FEATURES_DIR = REPO_ROOT / "Results" / "COMET" / "MIL"
TOKEN_DIM = 512
MAX_AUGMENTATION_ATTEMPTS = 10
INDEX_COLUMNS = (
    "case_id",
    "patient_id",
    "lesion_id",
    "label",
    "mask_source",
    "augmentation_id",
    "augmentation_seed",
    "bag_size",
    "scan_depth",
    "window_start",
    "window_end",
    "pad_before",
    "pad_after",
    "n_content",
    "truncated_lesion",
    "input_height",
    "input_width",
    "feature_dim",
    "file",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument(
        "--num-augmentations",
        type=int,
        default=10,
        help="Augmented variants per lesion in addition to the original.",
    )
    parser.add_argument("--augmentation-seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32, help="Slices per encoder forward pass.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-amp", action="store_true", help="Disable fp16 autocast on CUDA.")
    parser.add_argument(
        "--no-cudnn",
        action="store_true",
        help="Disable cuDNN (workaround for CUDNN_STATUS_NOT_INITIALIZED / driver mismatches).",
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_ARCHIVE, help="encoder-1.0.4.pt.zip")
    parser.add_argument("--worc-root", type=Path, default=WORC_ROOT)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Default: data/comet/cache/<dataset>_mil_bags.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help=(
            "Feature index CSV. Default: Results/COMET/MIL/"
            "<dataset>_mil_features.csv or <dataset>_mil_augmented_features.csv."
        ),
    )
    parser.add_argument(
        "--bag-size",
        type=int,
        default=None,
        help="Override median bag size (default: median whole-scan depth).",
    )
    parser.add_argument(
        "--max-xy",
        type=int,
        default=512,
        help=(
            "Downsample in-plane so max(X, Y) <= this before 3D augs "
            "(default: 512). Set <=0 to disable."
        ),
    )
    parser.add_argument(
        "--z-margin",
        type=int,
        default=2,
        help="Extra Z slices kept around the bag window before augs (default: 2).",
    )
    parser.add_argument("--patients", nargs="+", default=None, help="Only these patient IDs.")
    parser.add_argument("--max-patients", type=int, default=None, help="Only the first N patients.")
    parser.add_argument("--overwrite", action="store_true", help="Recompute existing cache files.")
    return parser.parse_args()


def resolve_cli_path(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def default_output_csv(dataset: str, num_augmentations: int) -> Path:
    suffix = "mil_augmented_features" if num_augmentations > 0 else "mil_features"
    return DEFAULT_FEATURES_DIR / f"{dataset}_{suffix}.csv"


def variant_seed(base_seed: int, case_id: str, augmentation_id: int, attempt: int) -> int:
    case_offset = zlib.crc32(case_id.encode("utf-8"))
    return (base_seed * 1_000_003 + case_offset + augmentation_id * 1_009 + attempt) % (2**31 - 1)


def seed_transforms(transforms: list, seed: int) -> list:
    for offset, transform in enumerate(transforms):
        inner = transform.f if isinstance(transform, RandomApply) else transform
        if isinstance(inner, monai_transforms.Randomizable):
            inner.set_random_state(seed=(seed + offset) % (2**32 - 1))
    return transforms


def build_processor(seed: int | None) -> Tomo3DProcessor:
    if seed is None:
        augs = None
    else:
        set_determinism(seed=seed)
        augs = lambda keys: seed_transforms(Tomo3DProcessor.base_volume_augs(keys), seed)  # noqa: E731
    return Tomo3DProcessor(Tomo3DProcessor.Config(rotate_3d="never"), augs, with_segmask=True)


def ensure_checkpoint(path: Path) -> Path:
    path = resolve_cli_path(path)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {M3_MODELS[DEFAULT_MODEL]} -> {path}")
        torch.hub.download_url_to_file(M3_MODELS[DEFAULT_MODEL], str(path))
    return path


@torch.inference_mode()
def encode_slice_tokens(
    encoder: torch.nn.Module,
    squeezer: torch.nn.Module,
    images: torch.Tensor,
    batch_size: int,
    device: torch.device,
    amp: bool,
) -> torch.Tensor:
    """Same frozen encoder+squeezer path as ``experiments/COMET/feature_extraction.py``."""
    tokens = []
    for chunk in images.split(batch_size):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            _, pooled = squeezer(encoder(chunk.to(device, non_blocking=True)))
        flattened = pooled.flatten(1)
        if not torch.isfinite(flattened).all():
            raise FloatingPointError("Encoder/squeezer produced non-finite tokens")
        tokens.append(flattened.to(torch.float16).cpu())
    stacked = torch.cat(tokens)
    if stacked.ndim != 2:
        raise ValueError(f"Expected (S, D) tokens, got {tuple(stacked.shape)}")
    return stacked


def iter_lesions(dataset: str, worc_root: Path, patients: list[str] | None, max_patients: int | None):
    dataset_root = worc_root / dataset
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Missing WORC dataset directory: {dataset_root}")
    patient_dirs = sorted(path for path in dataset_root.iterdir() if path.is_dir())
    if patients is not None:
        wanted = set(patients)
        patient_dirs = [path for path in patient_dirs if path.name in wanted]
        missing = wanted - {path.name for path in patient_dirs}
        if missing:
            raise FileNotFoundError(f"Unknown patients for {dataset}: {sorted(missing)}")
    if max_patients is not None:
        patient_dirs = patient_dirs[:max_patients]
    for patient_dir in patient_dirs:
        for lesion_number, (lesion_id, mask_path, mask_source) in enumerate(
            discover_lesion_masks(dataset, patient_dir), start=1
        ):
            case_id = f"{safe_identifier(patient_dir.name)}--{safe_identifier(lesion_id)}--{lesion_number}"
            yield patient_dir, case_id, lesion_id, mask_path, mask_source


def collect_scan_depths(lesions) -> tuple[list[int], dict[str, int]]:
    """Unique image-path depths for bag_size; also map case_id -> depth."""
    depth_by_image: dict[str, int] = {}
    depth_by_case: dict[str, int] = {}
    for patient_dir, case_id, lesion_id, _mask_path, _mask_source in lesions:
        image_path = resolve_image_path(patient_dir, lesion_id)
        key = str(image_path.resolve())
        if key not in depth_by_image:
            depth_by_image[key] = image_depth(image_path)
        depth_by_case[case_id] = depth_by_image[key]
    return list(depth_by_image.values()), depth_by_case


def main() -> None:
    args = parse_args()
    if args.num_augmentations < 0:
        raise SystemExit("--num-augmentations must be >= 0")
    if args.bag_size is not None and args.bag_size < 1:
        raise SystemExit("--bag-size must be >= 1")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available")
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.set_device(device)
        torch.empty(1, device=device).fill_(0)
        if args.no_cudnn:
            torch.backends.cudnn.enabled = False
            print("cuDNN disabled (--no-cudnn)")
        print(
            f"torch={torch.__version__} cuda={torch.version.cuda} "
            f"device={torch.cuda.get_device_name(device)}"
        )
    amp = device.type == "cuda" and not args.no_amp
    worc_root = resolve_cli_path(args.worc_root)
    cache_dir = (
        resolve_cli_path(args.cache_dir)
        if args.cache_dir
        else DEFAULT_CACHE_ROOT / f"{args.dataset}_mil_bags"
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_csv = (
        resolve_cli_path(args.output_csv)
        if args.output_csv is not None
        else default_output_csv(args.dataset, args.num_augmentations)
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    lesions = list(iter_lesions(args.dataset, worc_root, args.patients, args.max_patients))
    depths, depth_by_case = collect_scan_depths(lesions)
    bag_size = int(args.bag_size) if args.bag_size is not None else compute_bag_size(depths)
    bag_meta = {
        "dataset": args.dataset,
        "bag_size": bag_size,
        "bag_size_source": "cli" if args.bag_size is not None else "median_scan_depth",
        "n_unique_images": len(depths),
        "depth_min": int(min(depths)) if depths else None,
        "depth_max": int(max(depths)) if depths else None,
        "depth_median": float(pd.Series(depths).median()) if depths else None,
        "depths": depths,
    }
    (cache_dir / "bag_meta.json").write_text(json.dumps(bag_meta, indent=2), encoding="utf-8")
    (output_csv.parent / f"{args.dataset}_mil_bag_meta.json").write_text(
        json.dumps(bag_meta, indent=2), encoding="utf-8"
    )

    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config.update(
        {
            "cache_dir": str(cache_dir),
            "output_csv": str(output_csv),
            "amp": amp,
            "bag_size": bag_size,
            "feature": "squeezer_token_512_mil_bag",
            "fov": "full_scan",
            "encoder_frozen": True,
            "squeezer_frozen": True,
        }
    )
    (cache_dir / "cache_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    model = M3Model(str(ensure_checkpoint(args.checkpoint)), device_identifier=str(device))
    encoder = model["encoder"]
    squeezer = model["squeezer"]
    encoder.eval().requires_grad_(False)
    squeezer.eval().requires_grad_(False)

    pinfo = load_pinfo(args.dataset)
    rows: list[dict] = []
    start = time.time()
    truncated_count = 0
    max_xy = None if args.max_xy is None or int(args.max_xy) <= 0 else int(args.max_xy)
    z_margin = max(0, int(args.z_margin))
    print(
        f"{args.dataset}: {len(lesions)} lesions, K={args.num_augmentations}, "
        f"bag_size={bag_size}, max_xy={max_xy}, z_margin={z_margin}, device={device}"
    )

    for lesion_index, (patient_dir, case_id, lesion_id, mask_path, mask_source) in enumerate(
        lesions, start=1
    ):
        patient_id = patient_dir.name
        label = int(resolve_label(args.dataset, patient_id, lesion_id, pinfo))
        scan_depth = int(depth_by_case[case_id])
        lesion_t0 = time.time()

        # Load once, downsample XY, pick bag window on the full Z, then crop Z
        # to that window (+ margin) so 3D augs never touch the unused slabs.
        full = load_worc_volume(
            resolve_image_path(patient_dir, lesion_id),
            mask_path,
        )
        image, label_vol = full["image"], full["label"]
        if max_xy is not None:
            image, label_vol = downsample_volume_xy(image, label_vol, max_edge_len=max_xy)
        z_min0, z_max0 = lesion_z_extent(label_vol)
        n0 = int(label_vol.shape[-1])
        base_window = select_bag_window(n0, z_min0, z_max0, bag_size)
        if base_window.truncated_lesion:
            truncated_count += 1
        crop_start, crop_end = expand_z_window(
            base_window.start, base_window.end, n0, margin=z_margin
        )
        image, label_vol = crop_volume_z(image, label_vol, crop_start, crop_end)
        volume = {"image": image, "label": label_vol}

        for augmentation_id in range(args.num_augmentations + 1):
            out_path = cache_dir / f"{case_id}__aug{augmentation_id}.pt"
            if out_path.is_file() and not args.overwrite:
                entry = torch.load(out_path, map_location="cpu", weights_only=True)
            else:
                entry = None
                for attempt in range(MAX_AUGMENTATION_ATTEMPTS if augmentation_id else 1):
                    seed = None if augmentation_id == 0 else variant_seed(
                        args.augmentation_seed, case_id, augmentation_id, attempt
                    )
                    try:
                        processor = build_processor(seed)
                        processed = processor(
                            {"image": volume["image"].clone(), "label": volume["label"].clone()}
                        )
                        z_min, z_max = lesion_z_extent(processed["label"])
                        n_slices = int(processed["label"].shape[-1])
                        window = select_bag_window(n_slices, z_min, z_max, bag_size)
                        stack = window_rgb_stack(
                            processor, processed, window.start, window.end
                        )
                    except ValueError as error:
                        if augmentation_id == 0:
                            raise ValueError(f"{case_id}: {error}") from error
                        continue
                    content_tokens = encode_slice_tokens(
                        encoder, squeezer, stack, args.batch_size, device, amp
                    )
                    if content_tokens.shape[0] != window.n_content:
                        raise ValueError(
                            f"{case_id}: expected {window.n_content} tokens, "
                            f"got {content_tokens.shape[0]}"
                        )
                    if int(content_tokens.shape[-1]) != TOKEN_DIM:
                        raise ValueError(
                            f"{case_id}: expected token dim {TOKEN_DIM}, "
                            f"got {int(content_tokens.shape[-1])}"
                        )
                    tokens, mask = pack_bag_tokens(
                        content_tokens, window.pad_before, window.pad_after
                    )
                    entry = {
                        "tokens": tokens,
                        "mask": mask,
                        # Store window in original full-scan coordinates.
                        "window_start": int(crop_start + window.start),
                        "window_end": int(crop_start + window.end),
                        "pad_before": window.pad_before,
                        "pad_after": window.pad_after,
                        "bag_size": bag_size,
                        "truncated_lesion": bool(
                            base_window.truncated_lesion or window.truncated_lesion
                        ),
                        "augmentation_seed": -1 if seed is None else seed,
                        "input_shape": torch.tensor(stack.shape[-2:], dtype=torch.long),
                    }
                    torch.save(entry, out_path)
                    break
                if entry is None:
                    warnings.warn(
                        f"{case_id} aug{augmentation_id}: lesion lost in every attempt, skipped",
                        stacklevel=1,
                    )
                    continue

            tokens = entry["tokens"]
            if tuple(tokens.shape) != (bag_size, TOKEN_DIM):
                raise ValueError(
                    f"{case_id} aug{augmentation_id}: expected tokens "
                    f"({bag_size}, {TOKEN_DIM}), got {tuple(tokens.shape)}"
                )
            rows.append(
                {
                    "case_id": case_id,
                    "patient_id": patient_id,
                    "lesion_id": lesion_id,
                    "label": label,
                    "mask_source": mask_source or "",
                    "augmentation_id": augmentation_id,
                    "augmentation_seed": int(entry["augmentation_seed"]),
                    "bag_size": int(entry["bag_size"]),
                    "scan_depth": scan_depth,
                    "window_start": int(entry["window_start"]),
                    "window_end": int(entry["window_end"]),
                    "pad_before": int(entry["pad_before"]),
                    "pad_after": int(entry["pad_after"]),
                    "n_content": int(entry["window_end"]) - int(entry["window_start"]) + 1,
                    "truncated_lesion": bool(entry.get("truncated_lesion", False)),
                    "input_height": int(entry["input_shape"][0]),
                    "input_width": int(entry["input_shape"][1]),
                    "feature_dim": TOKEN_DIM,
                    "file": out_path.name,
                }
            )

        elapsed = time.time() - start
        lesion_min = (time.time() - lesion_t0) / 60.0
        print(
            f"  [{lesion_index}/{len(lesions)}] {case_id} label={label} "
            f"({lesion_min:.1f} min this lesion, {elapsed / 60:.1f} min total)"
        )

    index = pd.DataFrame(rows, columns=INDEX_COLUMNS)
    index.to_csv(output_csv, index=False)
    if args.num_augmentations > 0 and args.output_csv is None:
        orig_csv = default_output_csv(args.dataset, num_augmentations=0)
        orig_rows = index.loc[index["augmentation_id"] == 0].copy()
        orig_rows.to_csv(orig_csv, index=False)
        print(f"Wrote {len(orig_rows)} original bags -> {orig_csv}")
    total_bytes = sum(path.stat().st_size for path in cache_dir.glob("*.pt"))
    print(f"Wrote {len(index)} variants of {index['case_id'].nunique()} lesions -> {output_csv}")
    print(f"Bag cache ({total_bytes / 1024**3:.2f} GB) -> {cache_dir}")
    print(f"bag_size={bag_size}")
    print(f"lesions with truncated (center-cropped) bags: {truncated_count}/{len(lesions)}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
