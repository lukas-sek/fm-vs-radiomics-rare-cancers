from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import SimpleITK as sitk

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_nnFoundation_lesion_patches import (  # noqa: E402
    PATCH_SIZE,
    PATCH_SPACING,
    configure_resampler,
    create_normalized_patch,
    make_source_support,
)


def make_image(values: np.ndarray) -> sitk.Image:
    image = sitk.GetImageFromArray(values.astype(np.float32))
    image.SetSpacing((2.0, 2.0, 2.0))
    image.SetOrigin((13.0, -7.0, 21.0))
    image.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    return image


class BuildWorcLesionPatchesTests(unittest.TestCase):
    def test_geometry_centering_and_valid_only_zscore(self) -> None:
        z, y, x = np.indices((9, 9, 9), dtype=np.float32)
        image = make_image(x + 2.0 * y + 4.0 * z)
        center = image.TransformContinuousIndexToPhysicalPoint((4.0, 4.0, 4.0))

        patch, mean, std, valid_fraction = create_normalized_patch(
            image, center, background_value=-1000.0
        )

        self.assertEqual(patch.GetSize(), PATCH_SIZE)
        self.assertEqual(patch.GetSpacing(), PATCH_SPACING)
        self.assertEqual(patch.GetDirection(), image.GetDirection())
        self.assertEqual(patch.GetPixelID(), sitk.sitkFloat32)
        patch_center = patch.TransformContinuousIndexToPhysicalPoint(
            tuple((size - 1.0) / 2.0 for size in PATCH_SIZE)
        )
        np.testing.assert_allclose(patch_center, center, atol=1e-7)

        support_resampler = configure_resampler(
            center,
            image.GetDirection(),
            sitk.sitkNearestNeighbor,
            0.0,
            sitk.sitkUInt8,
        )
        support = support_resampler.Execute(make_source_support(image))
        valid = sitk.GetArrayFromImage(support) > 0
        normalized = sitk.GetArrayFromImage(patch)

        self.assertGreater(std, 0.0)
        self.assertTrue(np.isfinite(mean))
        self.assertAlmostEqual(valid_fraction, float(valid.mean()), places=12)
        self.assertAlmostEqual(float(normalized[valid].mean()), 0.0, places=6)
        self.assertAlmostEqual(float(normalized[valid].std()), 1.0, places=6)
        self.assertTrue(np.all(normalized[~valid] == 0.0))

    def test_constant_valid_region_is_rejected(self) -> None:
        image = make_image(np.full((7, 7, 7), 5.0, dtype=np.float32))
        center = image.TransformContinuousIndexToPhysicalPoint((3.0, 3.0, 3.0))

        with self.assertRaisesRegex(ValueError, "zero or invalid variance"):
            create_normalized_patch(image, center, background_value=5.0)


if __name__ == "__main__":
    unittest.main()
