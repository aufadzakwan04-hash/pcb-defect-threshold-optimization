"""
pcb_pipeline.py
Mesin pemrosesan dan evaluasi untuk Optimasi Threshold Deteksi Cacat PCB:
1. Input & Validasi Citra (Pasangan Template-Test atau Citra Tunggal)
2. Resize & Normalisasi Pencahayaan
3. Filtering & Segmentasi (Otsu + Optimasi Threshold + Operasi Morfologi)
4. Ekstraksi Fitur Kontur/Komponen Terhubung
5. Latih/Uji Model Klasifikasi (Heuristic & Supervised Random Forest)
6. Deteksi & Klasifikasi Cacat
7. Evaluasi Precision-Recall, PR-AUC, IoU, dan Confusion Matrix
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import auc, confusion_matrix

from prepare_deeppcb import (
    CLASS_COLORS_RGB,
    DEEPPCB_CLASSES,
    annotations_to_masks,
    parse_deeppcb_annotation_text,
    verify_labels_and_classes,
)


@dataclass
class PipelineConfig:
    target_size: int = 640
    normalize_illumination: bool = True
    filter_type: str = "gaussian"          # "gaussian" | "median" | "none"
    filter_kernel: int = 3                 # ganjil: 3, 5, 7
    threshold_mode: str = "auto_optimize"  # "otsu" | "otsu_offset" | "manual" | "auto_optimize"
    otsu_offset: int = 0                   # -60 .. +60
    manual_threshold: int = 45             # 1 .. 254
    optimize_metric: str = "f1"            # "f1" | "precision" | "recall" | "iou"
    allow_threshold_optimization: bool = True
    morph_shape: str = "ellipse"           # "ellipse" | "rect"
    open_kernel: int = 3                   # 1, 3, 5, 7
    close_kernel: int = 5                  # 1, 3, 5, 7, 9
    morph_iterations: int = 1              # 1 .. 3
    min_defect_area: int = 16              # filter noise piksel mikro
    selected_class_ids: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 5, 6])
    classifier_mode: str = "heuristic"     # "heuristic" | "random_forest"


def ensure_rgb_uint8(img: np.ndarray) -> np.ndarray:
    """Menjamin citra berformat RGB 3-kanal uint8."""
    if img is None:
        raise ValueError("Citra input bernilai None.")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    return img[:, :, :3].astype(np.uint8)


def preprocess_and_normalize(
    test_rgb: np.ndarray,
    template_rgb: Optional[np.ndarray],
    target_size: int = 640,
    normalize_illumination: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[int, int]]:
    """
    Tahap 2: Resize ke target_size x target_size dan normalisasi pencahayaan.
    Mengembalikan:
      test_resized_rgb, temp_resized_rgb, test_norm_gray, temp_norm_gray, orig_hw
    """
    test_rgb = ensure_rgb_uint8(test_rgb)
    orig_h, orig_w = test_rgb.shape[:2]

    test_resized = cv2.resize(
        test_rgb, (target_size, target_size), interpolation=cv2.INTER_AREA
    )
    test_gray = cv2.cvtColor(test_resized, cv2.COLOR_RGB2GRAY)

    if template_rgb is not None:
        temp_rgb = ensure_rgb_uint8(template_rgb)
        temp_resized = cv2.resize(
            temp_rgb, (target_size, target_size), interpolation=cv2.INTER_AREA
        )
        temp_gray = cv2.cvtColor(temp_resized, cv2.COLOR_RGB2GRAY)
    else:
        # Mode citra tunggal (rekaman sendiri tanpa template):
        # Estimasi latar belakang lokal menggunakan median filter kernel besar
        temp_gray = cv2.medianBlur(test_gray, 31)
        temp_resized = cv2.cvtColor(temp_gray, cv2.COLOR_GRAY2RGB)

    if normalize_illumination:
        mean_t, std_t = float(np.mean(test_gray)), float(np.std(test_gray)) + 1e-6
        mean_r, std_r = float(np.mean(temp_gray)), float(np.std(temp_gray)) + 1e-6
        matched = (test_gray.astype(np.float32) - mean_t) * (std_r / std_t) + mean_r
        test_norm = np.clip(matched, 0, 255).astype(np.uint8)
    else:
        test_norm = test_gray.copy()

    return test_resized, temp_resized, test_norm, temp_gray, (orig_h, orig_w)


def compute_filtered_difference(
    test_norm: np.ndarray,
    temp_norm: np.ndarray,
    filter_type: str = "gaussian",
    filter_kernel: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tahap 3a: Filtering noise & perhitungan peta selisih (difference map).
    Mengembalikan (diff_map, signed_diff) di mana signed_diff = test - temp.
    """
    k = max(1, int(filter_kernel))
    if k % 2 == 0:
        k += 1

    if filter_type == "gaussian" and k >= 3:
        t_filt = cv2.GaussianBlur(test_norm, (k, k), 0)
        r_filt = cv2.GaussianBlur(temp_norm, (k, k), 0)
    elif filter_type == "median" and k >= 3:
        t_filt = cv2.medianBlur(test_norm, k)
        r_filt = cv2.medianBlur(temp_norm, k)
    else:
        t_filt = test_norm
        r_filt = temp_norm

    diff_map = cv2.absdiff(t_filt, r_filt)
    signed_diff = t_filt.astype(np.int16) - r_filt.astype(np.int16)
    return diff_map, signed_diff


def apply_threshold_and_morphology(
    diff_map: np.ndarray,
    threshold_value: int,
    morph_shape: str = "ellipse",
    open_kernel: int = 3,
    close_kernel: int = 5,
    iterations: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tahap 3b: Binarisasi threshold + operasi morfologi (Opening & Closing).
    Mengembalikan (raw_binary_mask, morphed_mask).
    """
    t_val = int(np.clip(threshold_value, 1, 254))
    _, raw_bin = cv2.threshold(diff_map, t_val, 255, cv2.THRESH_BINARY)

    shape_flag = cv2.MORPH_ELLIPSE if morph_shape == "ellipse" else cv2.MORPH_RECT
    morphed = raw_bin.copy()

    if open_kernel >= 3:
        ok = open_kernel if open_kernel % 2 == 1 else open_kernel + 1
        se_open = cv2.getStructuringElement(shape_flag, (ok, ok))
        morphed = cv2.morphologyEx(
            morphed, cv2.MORPH_OPEN, se_open, iterations=max(1, iterations)
        )

    if close_kernel >= 3:
        ck = close_kernel if close_kernel % 2 == 1 else close_kernel + 1
        se_close = cv2.getStructuringElement(shape_flag, (ck, ck))
        morphed = cv2.morphologyEx(
            morphed, cv2.MORPH_CLOSE, se_close, iterations=max(1, iterations)
        )

    return raw_bin, morphed


def compute_binary_segmentation_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> Dict[str, float]:
    """Menghitung TP, FP, FN, TN, Precision, Recall, F1-score, dan IoU level piksel."""
    pred_bool = pred_mask > 0
    gt_bool = gt_mask > 0

    tp = int(np.logical_and(pred_bool, gt_bool).sum())
    fp = int(np.logical_and(pred_bool, np.logical_not(gt_bool)).sum())
    fn = int(np.logical_and(np.logical_not(pred_bool), gt_bool).sum())
    tn = int(np.logical_and(np.logical_not(pred_bool), np.logical_not(gt_bool)).sum())

    if tp + fp == 0 and tp + fn == 0:
        precision, recall, f1, iou = 1.0, 1.0, 1.0, 1.0
    else:
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "iou": float(iou),
    }


def sweep_thresholds_pr_curve(
    diff_map: np.ndarray,
    gt_mask: np.ndarray,
    morph_shape: str = "ellipse",
    open_kernel: int = 3,
    close_kernel: int = 5,
    iterations: int = 1,
    optimize_metric: str = "f1",
    step: int = 5,
) -> Tuple[pd.DataFrame, int, float]:
    """
    Melakukan sweep threshold dari 5 hingga 250 untuk menyusun kurva Precision-Recall
    serta menentukan nilai threshold optimal berdasarkan metrik target.
    """
    thresholds = list(range(5, 251, step))
    records: List[Dict] = []

    best_t = thresholds[0]
    best_score = -1.0

    for t in thresholds:
        _, morphed = apply_threshold_and_morphology(
            diff_map=diff_map,
            threshold_value=t,
            morph_shape=morph_shape,
            open_kernel=open_kernel,
            close_kernel=close_kernel,
            iterations=iterations,
        )
        m = compute_binary_segmentation_metrics(morphed, gt_mask)
        score = m.get(optimize_metric, m["f1"])
        if score > best_score:
            best_score = score
            best_t = t

        records.append(
            {
                "threshold": t,
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "iou": m["iou"],
                "tp": m["tp"],
                "fp": m["fp"],
                "fn": m["fn"],
            }
        )

    df_curve = pd.DataFrame(records)

    # Hitung PR-AUC dengan mengurutkan titik berdasarkan recall menaik
    df_sorted = df_curve.sort_values(by=["recall", "precision"], ascending=[True, False])
    recalls = np.concatenate(([0.0], df_sorted["recall"].to_numpy(), [1.0]))
    precisions = np.concatenate(([1.0], df_sorted["precision"].to_numpy(), [0.0]))
    pr_auc = float(auc(recalls, precisions))

    return df_curve, int(best_t), pr_auc


def extract_defect_features(
    morphed_mask: np.ndarray,
    diff_map: np.ndarray,
    signed_diff: np.ndarray,
    min_area: int = 16,
) -> Tuple[np.ndarray, List[Dict]]:
    """
    Tahap 4: Ekstraksi fitur dari setiap komponen terhubung pada binary mask.
    Mengembalikan (cleaned_mask, daftar_fitur_cacat).
    """
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        morphed_mask, connectivity=8
    )

    cleaned_mask = np.zeros_like(morphed_mask)
    features_list: List[Dict] = []

    defect_idx = 0
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area:
            continue

        defect_idx += 1
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])

        comp_mask = (labels == lbl).astype(np.uint8) * 255
        cleaned_mask = np.maximum(cleaned_mask, comp_mask)

        contours, _ = cv2.findContours(
            comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        perimeter = float(cv2.arcLength(contours[0], True)) if contours else 1.0
        hull_area = (
            float(cv2.contourArea(cv2.convexHull(contours[0]))) if contours else float(area)
        )

        aspect_ratio = float(max(w, h)) / float(max(1, min(w, h)))
        extent = float(area) / float(max(1, w * h))
        solidity = float(area) / float(max(1.0, hull_area))
        circularity = (
            float(4.0 * np.pi * area / (perimeter * perimeter))
            if perimeter > 0
            else 0.0
        )

        comp_bool = labels == lbl
        mean_diff = float(np.mean(diff_map[comp_bool]))
        max_diff = float(np.max(diff_map[comp_bool]))
        mean_signed = float(np.mean(signed_diff[comp_bool]))
        confidence = float(np.clip(mean_diff / 255.0, 0.01, 1.0))

        features_list.append(
            {
                "defect_id": defect_idx,
                "x1": x,
                "y1": y,
                "x2": x + w,
                "y2": y + h,
                "width": w,
                "height": h,
                "centroid_x": round(cx, 1),
                "centroid_y": round(cy, 1),
                "area": area,
                "aspect_ratio": round(aspect_ratio, 3),
                "extent": round(extent, 3),
                "solidity": round(solidity, 3),
                "circularity": round(circularity, 3),
                "mean_diff": round(mean_diff, 2),
                "max_diff": round(max_diff, 2),
                "mean_signed_diff": round(mean_signed, 2),
                "confidence": round(confidence, 3),
            }
        )

    return cleaned_mask, features_list


FEATURE_COLUMNS = [
    "area",
    "width",
    "height",
    "aspect_ratio",
    "extent",
    "solidity",
    "circularity",
    "mean_diff",
    "max_diff",
    "mean_signed_diff",
]


def classify_defect_heuristic(feat: Dict) -> int:
    """
    Klasifikasi berbasis aturan fisik/morfologi PCB untuk 6 kelas DeepPCB:
    - Kehilangan tembaga (mean_signed_diff < 0): open (1), mousebite (3), pin-hole (6)
    - Kelebihan tembaga (mean_signed_diff >= 0): short (2), spur (4), copper (5)
    """
    signed = feat["mean_signed_diff"]
    circ = feat["circularity"]
    ar = feat["aspect_ratio"]
    area = feat["area"]

    if signed < 0:
        # Kehilangan material konduktor
        if circ >= 0.72 and area <= 260:
            return 6  # pin-hole
        if ar >= 1.65 or area >= 220:
            return 1  # open
        return 3      # mousebite
    else:
        # Kelebihan material konduktor
        if ar >= 2.2 and area >= 220:
            return 2  # short
        if circ >= 0.65 and area >= 180:
            return 5  # copper (spurious copper)
        return 4      # spur


def train_rf_defect_classifier(
    training_samples: List[Tuple[np.ndarray, np.ndarray, List[Dict]]],
    random_state: int = 42,
) -> Optional[RandomForestClassifier]:
    """
    Tahap 5: Melatih RandomForestClassifier pada fitur komponen cacat dari data latih.
    """
    X_rows: List[List[float]] = []
    y_rows: List[int] = []

    for temp_rgb, test_rgb, anns in training_samples:
        if not anns:
            continue
        _, _, t_norm, r_norm, _ = preprocess_and_normalize(test_rgb, temp_rgb)
        diff_map, signed_diff = compute_filtered_difference(t_norm, r_norm)
        otsu_t, _ = cv2.threshold(diff_map, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, morphed = apply_threshold_and_morphology(diff_map, int(otsu_t))
        _, feats = extract_defect_features(morphed, diff_map, signed_diff, min_area=12)

        for feat in feats:
            # Cocokkan komponen terdeteksi dengan IoU kotak ground-truth tertinggi
            best_iou = 0.0
            best_cls = None
            for ann in anns:
                ix1 = max(feat["x1"], ann["x1"])
                iy1 = max(feat["y1"], ann["y1"])
                ix2 = min(feat["x2"], ann["x2"])
                iy2 = min(feat["y2"], ann["y2"])
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                if inter > 0:
                    area_a = (feat["x2"] - feat["x1"]) * (feat["y2"] - feat["y1"])
                    area_b = (ann["x2"] - ann["x1"]) * (ann["y2"] - ann["y1"])
                    iou_val = inter / float(area_a + area_b - inter)
                    if iou_val > best_iou:
                        best_iou = iou_val
                        best_cls = ann["class_id"]

            if best_cls is not None and best_iou >= 0.2:
                X_rows.append([float(feat[c]) for c in FEATURE_COLUMNS])
                y_rows.append(int(best_cls))

    if len(set(y_rows)) < 2 or len(X_rows) < 6:
        return None

    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        random_state=random_state,
    )
    clf.fit(np.array(X_rows, dtype=np.float32), np.array(y_rows, dtype=np.int32))
    return clf


def build_visual_overlays(
    test_resized_rgb: np.ndarray,
    diff_map: np.ndarray,
    cleaned_mask: np.ndarray,
    predictions: List[Dict],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Membuat:
    1. heatmap_overlay: overlay intensitas selisih cacat pada citra PCB
    2. defect_map_overlay: peta cacat dengan kontur, bounding box, dan label kelas
    """
    # Heatmap intensitas perbedaan
    heatmap_bgr = cv2.applyColorMap(diff_map, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    heatmap_overlay = cv2.addWeighted(test_resized_rgb, 0.62, heatmap_rgb, 0.38, 0)

    # Peta cacat (kontur + bounding box + label)
    defect_map = test_resized_rgb.copy()
    mask_tint = np.zeros_like(defect_map)
    mask_tint[cleaned_mask > 0] = (255, 50, 50)
    defect_map = cv2.addWeighted(defect_map, 0.78, mask_tint, 0.22, 0)

    for pred in predictions:
        cls_id = pred["pred_class_id"]
        color = CLASS_COLORS_RGB.get(cls_id, (255, 0, 0))
        x1, y1, x2, y2 = pred["x1"], pred["y1"], pred["x2"], pred["y2"]
        cv2.rectangle(defect_map, (x1, y1), (x2, y2), color, 2)

        label_text = f"#{pred['defect_id']} {pred['pred_class_name']} ({pred['confidence']:.2f})"
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        ty1 = max(0, y1 - th - 6)
        cv2.rectangle(defect_map, (x1, ty1), (x1 + tw + 6, ty1 + th + 6), color, -1)
        cv2.putText(
            defect_map,
            label_text,
            (x1 + 3, ty1 + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return heatmap_overlay, defect_map


def compute_multiclass_confusion(
    predictions: List[Dict],
    gt_annotations: List[Dict],
    selected_class_ids: List[int],
) -> Tuple[np.ndarray, List[str]]:
    """
    Menghitung Confusion Matrix tingkat objek antar-kelas cacat berdasarkan IoU >= 0.25.
    """
    class_ids = sorted(selected_class_ids)
    labels_names = [DEEPPCB_CLASSES[cid] for cid in class_ids]

    if not gt_annotations or not predictions:
        return np.zeros((len(class_ids), len(class_ids)), dtype=int), labels_names

    y_true: List[int] = []
    y_pred: List[int] = []

    candidates: List[Tuple[float, int, int]] = []
    for pred_idx, pred in enumerate(predictions):
        for gt_idx, gt in enumerate(gt_annotations):
            ix1, iy1 = max(gt["x1"], pred["x1"]), max(gt["y1"], pred["y1"])
            ix2, iy2 = min(gt["x2"], pred["x2"]), min(gt["y2"], pred["y2"])
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            area_g = (gt["x2"] - gt["x1"]) * (gt["y2"] - gt["y1"])
            area_p = (pred["x2"] - pred["x1"]) * (pred["y2"] - pred["y1"])
            union = area_g + area_p - inter
            iou_val = inter / float(union) if union else 0.0
            if iou_val >= 0.33:
                candidates.append((iou_val, pred_idx, gt_idx))

    matched_predictions: set[int] = set()
    matched_annotations: set[int] = set()
    for _, pred_idx, gt_idx in sorted(candidates, reverse=True):
        if pred_idx in matched_predictions or gt_idx in matched_annotations:
            continue
        matched_predictions.add(pred_idx)
        matched_annotations.add(gt_idx)
        gt_class = gt_annotations[gt_idx]["class_id"]
        pred_class = predictions[pred_idx]["pred_class_id"]
        if gt_class in class_ids and pred_class in class_ids:
            y_true.append(gt_class)
            y_pred.append(pred_class)

    if not y_true:
        return np.zeros((len(class_ids), len(class_ids)), dtype=int), labels_names

    cm = confusion_matrix(y_true, y_pred, labels=class_ids)
    return cm, labels_names


def compute_object_detection_metrics(
    predictions: List[Dict],
    gt_annotations: List[Dict],
    iou_threshold: float = 0.33,
) -> Dict[str, float | int]:
    """Evaluate one-to-one, same-class box matches using DeepPCB's IoU criterion."""
    candidates: List[Tuple[float, int, int]] = []
    for pred_idx, pred in enumerate(predictions):
        for gt_idx, gt in enumerate(gt_annotations):
            if pred["pred_class_id"] != gt["class_id"]:
                continue
            ix1, iy1 = max(pred["x1"], gt["x1"]), max(pred["y1"], gt["y1"])
            ix2, iy2 = min(pred["x2"], gt["x2"]), min(pred["y2"], gt["y2"])
            intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            pred_area = (pred["x2"] - pred["x1"]) * (pred["y2"] - pred["y1"])
            gt_area = (gt["x2"] - gt["x1"]) * (gt["y2"] - gt["y1"])
            union = pred_area + gt_area - intersection
            iou = intersection / union if union else 0.0
            if iou >= iou_threshold:
                candidates.append((iou, pred_idx, gt_idx))

    matched_predictions: set[int] = set()
    matched_annotations: set[int] = set()
    for _, pred_idx, gt_idx in sorted(candidates, reverse=True):
        if pred_idx not in matched_predictions and gt_idx not in matched_annotations:
            matched_predictions.add(pred_idx)
            matched_annotations.add(gt_idx)

    tp = len(matched_predictions)
    fp = len(predictions) - tp
    fn = len(gt_annotations) - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "iou_threshold": float(iou_threshold),
    }


def run_pcb_inspection_pipeline(
    test_rgb: np.ndarray,
    template_rgb: Optional[np.ndarray] = None,
    annotation_text: Optional[str] = None,
    gt_mask_img: Optional[np.ndarray] = None,
    config: Optional[PipelineConfig] = None,
    rf_classifier: Optional[RandomForestClassifier] = None,
) -> Dict:
    """
    Menjalankan seluruh alur 7 tahap dari awal hingga akhir.
    """
    cfg = config or PipelineConfig()

    # Tahap 2: Resize & Normalisasi
    test_resized, temp_resized, test_norm, temp_norm, (orig_h, orig_w) = (
        preprocess_and_normalize(
            test_rgb=test_rgb,
            template_rgb=template_rgb,
            target_size=cfg.target_size,
            normalize_illumination=cfg.normalize_illumination,
        )
    )

    # Tahap 3a: Filtering & Difference Map
    diff_map, signed_diff = compute_filtered_difference(
        test_norm=test_norm,
        temp_norm=temp_norm,
        filter_type=cfg.filter_type,
        filter_kernel=cfg.filter_kernel,
    )

    # Parsing ground-truth label/mask bila tersedia
    gt_annotations: List[Dict] = []
    gt_binary_mask: Optional[np.ndarray] = None
    has_ground_truth = False

    if annotation_text is not None and annotation_text.strip():
        raw_anns = parse_deeppcb_annotation_text(
            raw_text=annotation_text,
            img_width=orig_w,
            img_height=orig_h,
            allowed_class_ids=cfg.selected_class_ids,
        )
        # Skalakan koordinat jika resolusi asli berbeda dari target_size
        sx = cfg.target_size / float(max(1, orig_w))
        sy = cfg.target_size / float(max(1, orig_h))
        for ann in raw_anns:
            gt_annotations.append(
                {
                    **ann,
                    "x1": int(round(ann["x1"] * sx)),
                    "y1": int(round(ann["y1"] * sy)),
                    "x2": int(round(ann["x2"] * sx)),
                    "y2": int(round(ann["y2"] * sy)),
                }
            )
        gt_binary_mask, _ = annotations_to_masks(
            gt_annotations,
            img_shape=(cfg.target_size, cfg.target_size),
            refine_inside_box=False,
        )
        has_ground_truth = True
    elif gt_mask_img is not None:
        mask_gray = (
            cv2.cvtColor(ensure_rgb_uint8(gt_mask_img), cv2.COLOR_RGB2GRAY)
            if gt_mask_img.ndim == 3
            else gt_mask_img
        )
        mask_resized = cv2.resize(
            mask_gray,
            (cfg.target_size, cfg.target_size),
            interpolation=cv2.INTER_NEAREST,
        )
        _, gt_binary_mask = cv2.threshold(mask_resized, 127, 255, cv2.THRESH_BINARY)
        has_ground_truth = True

    # Verifikasi ketersediaan label dan kelas target
    verification = verify_labels_and_classes(
        annotations=gt_annotations,
        selected_class_ids=cfg.selected_class_ids,
        has_ground_truth=has_ground_truth,
    )

    # Hitung Otsu threshold dasar
    otsu_val, _ = cv2.threshold(diff_map, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_threshold = int(round(otsu_val))

    # Evaluasi sweep PR curve & optimasi threshold bila ground-truth tersedia
    pr_curve_df: Optional[pd.DataFrame] = None
    optimal_threshold = otsu_threshold
    pr_auc = None

    if gt_binary_mask is not None and cfg.allow_threshold_optimization:
        pr_curve_df, optimal_threshold, pr_auc = sweep_thresholds_pr_curve(
            diff_map=diff_map,
            gt_mask=gt_binary_mask,
            morph_shape=cfg.morph_shape,
            open_kernel=cfg.open_kernel,
            close_kernel=cfg.close_kernel,
            iterations=cfg.morph_iterations,
            optimize_metric=cfg.optimize_metric,
            step=5,
        )

    # Tentukan threshold aktif sesuai mode pilihan
    if cfg.threshold_mode == "otsu":
        applied_threshold = otsu_threshold
    elif cfg.threshold_mode == "otsu_offset":
        applied_threshold = int(np.clip(otsu_threshold + cfg.otsu_offset, 1, 254))
    elif cfg.threshold_mode == "manual":
        applied_threshold = int(np.clip(cfg.manual_threshold, 1, 254))
    elif cfg.threshold_mode == "auto_optimize":
        applied_threshold = (
            optimal_threshold
            if gt_binary_mask is not None
            else int(np.clip(otsu_threshold + cfg.otsu_offset, 1, 254))
        )
    else:
        applied_threshold = otsu_threshold

    # Tahap 3b: Terapkan Threshold + Morfologi
    raw_binary_mask, morphed_mask = apply_threshold_and_morphology(
        diff_map=diff_map,
        threshold_value=applied_threshold,
        morph_shape=cfg.morph_shape,
        open_kernel=cfg.open_kernel,
        close_kernel=cfg.close_kernel,
        iterations=cfg.morph_iterations,
    )

    # Tahap 4: Ekstraksi Fitur Kontur/Komponen
    cleaned_mask, features_list = extract_defect_features(
        morphed_mask=morphed_mask,
        diff_map=diff_map,
        signed_diff=signed_diff,
        min_area=cfg.min_defect_area,
    )

    # Tahap 5 & 6: Klasifikasi Cacat & Filter sesuai Subset Kelas
    predictions: List[Dict] = []
    for feat in features_list:
        if cfg.classifier_mode == "random_forest" and rf_classifier is not None:
            x_vec = np.array([[float(feat[c]) for c in FEATURE_COLUMNS]], dtype=np.float32)
            pred_cls_id = int(rf_classifier.predict(x_vec)[0])
        else:
            pred_cls_id = classify_defect_heuristic(feat)

        if pred_cls_id not in cfg.selected_class_ids:
            continue

        predictions.append(
            {
                **feat,
                "pred_class_id": pred_cls_id,
                "pred_class_name": DEEPPCB_CLASSES[pred_cls_id],
            }
        )

    # Sinkronkan mask akhir dengan prediksi kelas terpilih
    final_mask = np.zeros_like(cleaned_mask)
    for pred in predictions:
        x1, y1, x2, y2 = pred["x1"], pred["y1"], pred["x2"], pred["y2"]
        final_mask[y1:y2, x1:x2] = np.maximum(
            final_mask[y1:y2, x1:x2], cleaned_mask[y1:y2, x1:x2]
        )

    # Tahap 7: Metrik Evaluasi & Confusion Matrix
    eval_metrics = None
    object_metrics = None
    binary_cm = None
    multiclass_cm = None
    multiclass_labels = [DEEPPCB_CLASSES[cid] for cid in sorted(cfg.selected_class_ids)]

    if gt_binary_mask is not None:
        eval_metrics = compute_binary_segmentation_metrics(final_mask, gt_binary_mask)
        if pr_auc is not None:
            eval_metrics["pr_auc"] = pr_auc
        if gt_annotations:
            object_metrics = compute_object_detection_metrics(
                predictions=predictions,
                gt_annotations=gt_annotations,
            )
        binary_cm = np.array(
            [
                [eval_metrics["tn"], eval_metrics["fp"]],
                [eval_metrics["fn"], eval_metrics["tp"]],
            ],
            dtype=int,
        )
        multiclass_cm, multiclass_labels = compute_multiclass_confusion(
            predictions=predictions,
            gt_annotations=gt_annotations,
            selected_class_ids=cfg.selected_class_ids,
        )

    heatmap_overlay, defect_map_overlay = build_visual_overlays(
        test_resized_rgb=test_resized,
        diff_map=diff_map,
        cleaned_mask=final_mask,
        predictions=predictions,
    )

    return {
        "test_resized": test_resized,
        "temp_resized": temp_resized,
        "test_norm": test_norm,
        "temp_norm": temp_norm,
        "diff_map": diff_map,
        "raw_binary_mask": raw_binary_mask,
        "morphed_mask": morphed_mask,
        "final_mask": final_mask,
        "gt_binary_mask": gt_binary_mask,
        "heatmap_overlay": heatmap_overlay,
        "defect_map_overlay": defect_map_overlay,
        "otsu_threshold": otsu_threshold,
        "optimal_threshold": optimal_threshold,
        "applied_threshold": applied_threshold,
        "predictions": predictions,
        "gt_annotations": gt_annotations,
        "verification": verification,
        "eval_metrics": eval_metrics,
        "object_metrics": object_metrics,
        "pr_curve_df": pr_curve_df,
        "binary_cm": binary_cm,
        "multiclass_cm": multiclass_cm,
        "multiclass_labels": multiclass_labels,
        "disclaimer": (
            "CATATAN KEPATUHAN: Hasil deteksi dan optimasi threshold pada sistem ini "
            "merupakan prototipe indikatif untuk riset/inspeksi awal, bukan sertifikasi "
            "kelayakan alat atau standar kualitas produksi industri."
        ),
    }
