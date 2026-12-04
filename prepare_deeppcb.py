"""
prepare_deeppcb.py
Modul manajemen dataset DeepPCB:
- Pemetaan 6 kelas cacat PCB
- Parser anotasi bounding box (.txt) dan konversi ke binary/class mask
- Verifikasi ketersediaan label dan subset kelas target
- Pembagian split Train (800) / Validation (200) / Test (500)
- Generator sampel sintetis PCB (640x640) untuk uji mandiri
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

DEEPPCB_CLASSES: Dict[int, str] = {
    1: "open",
    2: "short",
    3: "mousebite",
    4: "spur",
    5: "copper",
    6: "pin-hole",
}

CLASS_NAME_TO_ID: Dict[str, int] = {v: k for k, v in DEEPPCB_CLASSES.items()}

CLASS_COLORS_RGB: Dict[int, Tuple[int, int, int]] = {
    1: (239, 68, 68),    # Merah - open
    2: (249, 115, 22),   # Oranye - short
    3: (234, 179, 8),    # Kuning - mousebite
    4: (34, 197, 94),    # Hijau - spur
    5: (59, 130, 246),   # Biru - copper
    6: (168, 85, 247),   # Ungu - pin-hole
}


def parse_deeppcb_annotation_text(
    raw_text: str,
    img_width: int = 640,
    img_height: int = 640,
    allowed_class_ids: Optional[List[int]] = None,
) -> List[Dict]:
    """
    Mem-parsing isi file anotasi DeepPCB.
    Mendukung pemisah spasi ('x1 y1 x2 y2 type') maupun koma ('x1,y1,x2,y2,type').
    """
    annotations: List[Dict] = []
    if not raw_text or not raw_text.strip():
        return annotations

    for line_idx, line in enumerate(raw_text.strip().splitlines(), start=1):
        clean_line = line.strip()
        if not clean_line or clean_line.startswith("#"):
            continue

        tokens = re.split(r"[\s,]+", clean_line)
        if len(tokens) < 5:
            continue

        try:
            x1 = int(round(float(tokens[0])))
            y1 = int(round(float(tokens[1])))
            x2 = int(round(float(tokens[2])))
            y2 = int(round(float(tokens[3])))
            cls_id = int(float(tokens[4]))
        except ValueError:
            continue

        # Abaikan background (0) atau ID di luar rentang 1..6
        if cls_id not in DEEPPCB_CLASSES:
            continue

        if allowed_class_ids is not None and cls_id not in allowed_class_ids:
            continue

        x1 = int(np.clip(min(x1, x2), 0, img_width - 1))
        y1 = int(np.clip(min(y1, y2), 0, img_height - 1))
        x2 = int(np.clip(max(x1 + 1, x2), 1, img_width))
        y2 = int(np.clip(max(y1 + 1, y2), 1, img_height))

        annotations.append(
            {
                "id": line_idx,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "class_id": cls_id,
                "class_name": DEEPPCB_CLASSES[cls_id],
            }
        )

    return annotations


def parse_deeppcb_annotation_file(
    txt_path: str | Path,
    img_width: int = 640,
    img_height: int = 640,
    allowed_class_ids: Optional[List[int]] = None,
) -> List[Dict]:
    """Membaca dan mem-parsing file anotasi .txt dari disk."""
    path = Path(txt_path)
    if not path.exists():
        return []
    raw_text = path.read_text(encoding="utf-8", errors="ignore")
    return parse_deeppcb_annotation_text(
        raw_text=raw_text,
        img_width=img_width,
        img_height=img_height,
        allowed_class_ids=allowed_class_ids,
    )


def annotations_to_masks(
    annotations: List[Dict],
    img_shape: Tuple[int, int] = (640, 640),
    diff_gray: Optional[np.ndarray] = None,
    refine_inside_box: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Mengonversi daftar bounding box DeepPCB menjadi:
    1. binary_mask (0 atau 255, uint8)
    2. class_mask (0 untuk background, 1..6 untuk ID kelas cacat, uint8)

    Jika diff_gray diberikan dan refine_inside_box=True, mask di dalam setiap
    kotak pembatas diperhalus menggunakan thresholding lokal agar lebih presisi
    pada piksel cacat dibandingkan kotak persegi penuh.
    """
    h, w = img_shape
    binary_mask = np.zeros((h, w), dtype=np.uint8)
    class_mask = np.zeros((h, w), dtype=np.uint8)

    for ann in annotations:
        x1, y1, x2, y2 = ann["x1"], ann["y1"], ann["x2"], ann["y2"]
        cls_id = ann["class_id"]

        if refine_inside_box and diff_gray is not None:
            patch = diff_gray[y1:y2, x1:x2]
            if patch.size > 0 and np.max(patch) > 10:
                _, patch_bin = cv2.threshold(
                    patch, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
                )
                if np.count_nonzero(patch_bin) > 0:
                    binary_mask[y1:y2, x1:x2] = np.maximum(
                        binary_mask[y1:y2, x1:x2], patch_bin
                    )
                    class_mask[y1:y2, x1:x2][patch_bin > 0] = cls_id
                    continue

        binary_mask[y1:y2, x1:x2] = 255
        class_mask[y1:y2, x1:x2] = cls_id

    return binary_mask, class_mask


def verify_labels_and_classes(
    annotations: List[Dict],
    selected_class_ids: List[int],
    has_ground_truth: bool,
) -> Dict:
    """
    Melakukan verifikasi ketersediaan label dan kesesuaian subset kelas target.
    """
    counts = {cls_id: 0 for cls_id in DEEPPCB_CLASSES}
    for ann in annotations:
        cid = ann["class_id"]
        if cid in counts:
            counts[cid] += 1

    available_selected = [cid for cid in selected_class_ids if counts.get(cid, 0) > 0]
    missing_selected = [cid for cid in selected_class_ids if counts.get(cid, 0) == 0]

    warnings: List[str] = []
    if not has_ground_truth:
        warnings.append(
            "Label/mask ground-truth tidak tersedia untuk citra ini. "
            "Sistem berjalan dalam mode inferensi (tanpa perhitungan Precision/Recall)."
        )
    elif len(annotations) == 0:
        warnings.append(
            "File label tersedia namun tidak ditemukan anotasi cacat untuk subset kelas yang dipilih."
        )
    elif missing_selected:
        missing_names = [DEEPPCB_CLASSES[cid] for cid in missing_selected]
        warnings.append(
            f"Kelas target berikut tidak ditemukan pada sampel aktif: {', '.join(missing_names)}. "
            "Pertimbangkan menambahkan rekaman sendiri atau memperluas sampel uji."
        )

    return {
        "has_ground_truth": has_ground_truth,
        "total_annotations": len(annotations),
        "class_counts": {DEEPPCB_CLASSES[k]: v for k, v in counts.items()},
        "selected_classes": [DEEPPCB_CLASSES[k] for k in selected_class_ids],
        "available_selected_classes": [DEEPPCB_CLASSES[k] for k in available_selected],
        "missing_selected_classes": [DEEPPCB_CLASSES[k] for k in missing_selected],
        "is_valid": has_ground_truth and len(available_selected) > 0,
        "warnings": warnings,
    }


def load_deeppcb_splits(
    pcbdata_dir: str | Path,
    val_ratio: float = 0.2,
    random_state: int = 42,
) -> Dict[str, List[Dict]]:
    """
    Memuat split resmi DeepPCB dari PCBData/trainval.txt (1000) dan PCBData/test.txt (500),
    lalu membagi trainval menjadi 'train' (800) dan 'val' (200) secara deterministik.
    """
    root = Path(pcbdata_dir)
    trainval_file = root / "trainval.txt"
    test_file = root / "test.txt"

    if not trainval_file.exists() or not test_file.exists():
        raise FileNotFoundError(
            f"File trainval.txt atau test.txt tidak ditemukan di direktori: {root}"
        )

    def _parse_index_file(index_path: Path) -> List[Dict]:
        items: List[Dict] = []
        for line in index_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            img_rel, ann_rel = parts[0], parts[1]
            img_stem = Path(img_rel).stem
            img_parent = root / Path(img_rel).parent
            temp_path = img_parent / f"{img_stem}_temp.jpg"
            test_path = img_parent / f"{img_stem}_test.jpg"
            ann_path = root / ann_rel

            if temp_path.exists() and test_path.exists():
                items.append(
                    {
                        "sample_id": img_stem,
                        "temp_path": str(temp_path),
                        "test_path": str(test_path),
                        "ann_path": str(ann_path) if ann_path.exists() else None,
                    }
                )
        return items

    trainval_items = _parse_index_file(trainval_file)
    test_items = _parse_index_file(test_file)

    train_items, val_items = train_test_split(
        trainval_items,
        test_size=val_ratio,
        random_state=random_state,
        shuffle=True,
    )

    return {
        "train": train_items,
        "val": val_items,
        "test": test_items,
    }


def generate_synthetic_pcb_sample(
    seed: int = 42,
    size: int = 640,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Menghasilkan pasangan citra PCB sintetis (template, test) berukuran 640x640
    beserta string anotasi DeepPCB yang valid untuk pengujian mandiri tanpa unduhan besar.
    """
    rng = np.random.default_rng(seed)

    # Buat template PCB bersih dengan jalur tembaga dan pad
    template = np.full((size, size, 3), (28, 35, 30), dtype=np.uint8)
    copper_color = (210, 215, 220)

    # Gambar grid jalur dan pad referensi
    for y in range(70, size - 60, 95):
        cv2.line(template, (50, y), (size - 50, y), copper_color, thickness=12)
        cv2.circle(template, (50, y), 18, copper_color, -1)
        cv2.circle(template, (size - 50, y), 18, copper_color, -1)

    for x in range(110, size - 80, 120):
        cv2.line(template, (x, 70), (x, 260), copper_color, thickness=10)
        cv2.circle(template, (x, 260), 15, copper_color, -1)

    # Tambahkan tekstur halus pada template
    noise_temp = rng.normal(0, 3.0, template.shape)
    template = np.clip(template.astype(np.float32) + noise_temp, 0, 255).astype(np.uint8)

    # Salin ke citra uji lalu sisipkan 6 tipe cacat sesuai kelas DeepPCB
    test_img = template.copy()
    ann_lines: List[str] = []

    # 1. open (putus jalur pada y=70)
    cv2.rectangle(test_img, (180, 62), (206, 78), (28, 35, 30), -1)
    ann_lines.append("178 60 208 80 1")

    # 2. short (jembatan tembaga antara y=165 dan y=260)
    cv2.line(test_img, (300, 165), (300, 260), copper_color, thickness=10)
    ann_lines.append("292 165 308 260 2")

    # 3. mousebite (gerigi tepi jalur pada y=355)
    cv2.circle(test_img, (240, 350), 7, (28, 35, 30), -1)
    ann_lines.append("231 341 249 359 3")

    # 4. spur (tonjolan keluar pada jalur y=450)
    cv2.rectangle(test_img, (390, 434), (404, 446), copper_color, -1)
    ann_lines.append("388 432 406 448 4")

    # 5. copper / spurious copper (bercak tembaga liar)
    cv2.circle(test_img, (480, 310), 11, copper_color, -1)
    ann_lines.append("467 297 493 323 5")

    # 6. pin-hole (lubang kecil di dalam pad (590, 545))
    cv2.circle(test_img, (590, 545), 5, (28, 35, 30), -1)
    ann_lines.append("583 538 597 552 6")

    # Simulasi sedikit variasi pencahayaan dan sensor noise pada citra uji
    gain = float(rng.uniform(0.95, 1.05))
    beta = float(rng.uniform(-5.0, 5.0))
    noise_test = rng.normal(0, 5.0, test_img.shape)
    test_img = np.clip(test_img.astype(np.float32) * gain + beta + noise_test, 0, 255).astype(
        np.uint8
    )

    return template, test_img, "\n".join(ann_lines)