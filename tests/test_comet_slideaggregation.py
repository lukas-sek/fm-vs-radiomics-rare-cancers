from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

PREPROCESS_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "COMET"
    / "Slideaggregation"
    / "preprocess.py"
)
spec = importlib.util.spec_from_file_location(
    "comet_slideagg_test_preprocess", PREPROCESS_PATH
)
if spec is None or spec.loader is None:
    raise ImportError(f"Cannot load {PREPROCESS_PATH}")
slideagg_preprocess = importlib.util.module_from_spec(spec)
spec.loader.exec_module(slideagg_preprocess)


class FakeProcessor:
    def extract_slices(self, processed: dict) -> list[dict[str, torch.Tensor]]:
        return processed["slices"]

    @staticmethod
    def repeat_channels(image: torch.Tensor) -> torch.Tensor:
        return image.expand(3, -1, -1)


def test_three_selected_slices_become_input_channels() -> None:
    processor = FakeProcessor()
    slices = []
    for z in range(7):
        image = torch.full((1, 32, 32), z / 10)
        label = (
            torch.ones((32, 32), dtype=torch.long)
            if 1 <= z <= 5
            else torch.zeros((32, 32), dtype=torch.long)
        )
        slices.append({"image": image, "label": label})

    image, indices = slideagg_preprocess.three_slice_channel_image(
        processor,
        {"slices": slices, "label": torch.ones((32, 32, 7), dtype=torch.long)},
    )

    assert indices == [2, 3, 4]
    assert image.shape == (1, 3, 32, 32)
    assert torch.allclose(
        image[0, :, 0, 0], torch.tensor([0.2, 0.3, 0.4]), atol=0.003
    )


def test_legacy_method_keeps_three_rgb_slice_inputs() -> None:
    processor = FakeProcessor()
    slices = []
    for z in range(7):
        image = torch.full((1, 32, 32), z / 10)
        label = (
            torch.ones((32, 32), dtype=torch.long)
            if 1 <= z <= 5
            else torch.zeros((32, 32), dtype=torch.long)
        )
        slices.append({"image": image, "label": label})

    images, indices = slideagg_preprocess.three_slice_rgb_stack(
        processor,
        {"slices": slices, "label": torch.ones((32, 32, 7), dtype=torch.long)},
    )

    assert indices == [2, 3, 4]
    assert images.shape == (3, 3, 32, 32)
    assert torch.allclose(
        images[:, :, 0, 0],
        torch.tensor([[0.2] * 3, [0.3] * 3, [0.4] * 3]),
        atol=0.003,
    )
