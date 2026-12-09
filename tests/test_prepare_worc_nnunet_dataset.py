from __future__ import annotations

import pytest
import SimpleITK as sitk

from scripts.prepare_worc_nnunet_dataset import (
    geometry_matches,
    nnunet_dataset_name,
    safe_identifier,
    same_voxel_grid,
    write_binary_mask,
)


def test_nnunet_dataset_name_uses_stable_cohort_id() -> None:
    assert nnunet_dataset_name("Melanoma") == "Dataset901_WORC_Melanoma"
    assert nnunet_dataset_name("Melanoma", 511) == "Dataset511_WORC_Melanoma"


def test_nnunet_dataset_name_rejects_invalid_id() -> None:
    with pytest.raises(ValueError):
        nnunet_dataset_name("Melanoma", 1000)


def test_safe_identifier_removes_filename_unsafe_characters() -> None:
    assert safe_identifier("Patient 01/lesion") == "Patient-01-lesion"


def test_header_difference_is_aligned_to_image(tmp_path) -> None:
    image = sitk.Image((4, 4, 4), sitk.sitkFloat32)
    mask = sitk.Image((4, 4, 4), sitk.sitkUInt8)
    mask[1, 1, 1] = 1
    mask.SetOrigin((0.5, 0.0, 0.0))
    mask.SetDirection(
        (
            0.9980281559388622,
            0.06176853998542206,
            0.01115558334040188,
            0.06176337976061885,
            -0.9980904938416072,
            0.0008070929597203827,
            -0.01118413491602841,
            0.0001164950039463704,
            0.9999374488243201,
        )
    )

    assert not geometry_matches(image, mask)
    assert same_voxel_grid(image, mask)

    output_path = tmp_path / "mask.nii.gz"
    write_binary_mask(mask, output_path, reference_image=image)
    aligned = sitk.ReadImage(str(output_path))

    assert geometry_matches(image, aligned)
    assert int(sitk.GetArrayFromImage(aligned).sum()) == 1


def test_size_mismatch_is_rejected(tmp_path) -> None:
    image = sitk.Image((4, 4, 4), sitk.sitkFloat32)
    mask = sitk.Image((5, 4, 4), sitk.sitkUInt8)

    assert not same_voxel_grid(image, mask)
    with pytest.raises(ValueError, match="different sizes"):
        write_binary_mask(mask, tmp_path / "mask.nii.gz", reference_image=image)
