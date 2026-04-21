"""DICOM → NIfTI 변환 스크립트 (NSCLC-Radiomics 전용)

입력:  data/raw/ 또는 metadata/nsclc_radiomics/ 아래 환자별 DICOM 폴더
출력:  data/processed/ct_nifti/LUNG1-xxx/
         ├── ct.nii.gz          # 원본 HU 보존된 3D CT (int16)
         └── gtv_mask.nii.gz    # CT와 동일 shape·affine인 binary mask (uint8)

CT와 mask의 좌표계(affine)를 일치시켜 저장하므로 C의 PyRadiomics
파이프라인에서 바로 사용 가능.

사용법:
    python scripts/dicom_to_nifti.py --src metadata/nsclc_radiomics --dst data/processed/ct_nifti
    python scripts/dicom_to_nifti.py --src metadata/nsclc_radiomics --dst data/processed/ct_nifti --patients LUNG1-001 LUNG1-002
"""
from __future__ import annotations

import argparse
import logging
import sys
import traceback
from pathlib import Path
from typing import Optional

import numpy as np
import pydicom
import SimpleITK as sitk

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def scan_series(patient_dir: Path) -> dict[str, list[Path]]:
    """환자 폴더 아래의 series를 Modality 기준으로 분류.

    returns:
        {"CT": [dcm path, ...], "RTSTRUCT": [...], "SEG": [...]}
    """
    result: dict[str, list[Path]] = {"CT": [], "RTSTRUCT": [], "SEG": []}
    for series_dir in _iter_series(patient_dir):
        dcm_files = sorted(series_dir.glob("*.dcm"))
        if not dcm_files:
            continue
        try:
            ds = pydicom.dcmread(dcm_files[0], stop_before_pixels=True)
        except Exception as e:
            log.warning(f"  read fail: {series_dir.name}: {e}")
            continue
        modality = getattr(ds, "Modality", "")
        if modality == "CT":
            result["CT"] = dcm_files
        elif modality == "RTSTRUCT":
            result["RTSTRUCT"] = dcm_files
        elif modality == "SEG":
            result["SEG"] = dcm_files
    return result


def _iter_series(patient_dir: Path):
    for study in patient_dir.iterdir():
        if not study.is_dir():
            continue
        for series in study.iterdir():
            if series.is_dir():
                yield series


def load_ct(ct_dir: Path) -> sitk.Image:
    """DICOM CT series → SimpleITK 3D 볼륨 (HU 원값 보존)."""
    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(str(ct_dir))
    if not series_ids:
        raise RuntimeError(f"No DICOM series found in {ct_dir}")
    files = reader.GetGDCMSeriesFileNames(str(ct_dir), series_ids[0])
    reader.SetFileNames(files)
    img = reader.Execute()
    if img.GetPixelID() != sitk.sitkInt16:
        img = sitk.Cast(img, sitk.sitkInt16)
    return img


def load_mask_seg(seg_path: Path, reference: sitk.Image) -> sitk.Image:
    """DICOM SEG → binary mask (reference CT와 같은 shape·affine으로 정렬).

    GTV-1이 여러 segment로 나뉘어 있으면 전부 OR로 합침.
    """
    seg_img = sitk.ReadImage(str(seg_path))
    arr = sitk.GetArrayFromImage(seg_img)
    if arr.ndim == 4:
        mask_arr = (arr.sum(axis=0) > 0).astype(np.uint8)
    else:
        mask_arr = (arr > 0).astype(np.uint8)

    mask = sitk.GetImageFromArray(mask_arr)
    mask.SetSpacing(seg_img.GetSpacing())
    mask.SetDirection(seg_img.GetDirection())
    mask.SetOrigin(seg_img.GetOrigin())