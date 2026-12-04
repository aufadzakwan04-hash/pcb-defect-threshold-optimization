"""
test_pipeline.py
Skrip automated testing untuk memvalidasi seluruh modul dan edge-case:
Jalankan dengan perintah: python test_pipeline.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from pcb_pipeline import (
    PipelineConfig,
    compute_multiclass_confusion,
    compute_object_detection_metrics,
    run_pcb_inspection_pipeline,
    train_rf_defect_classifier,
)
from prepare_deeppcb import (
    DEEPPCB_CLASSES,
    generate_synthetic_pcb_sample,
    load_deeppcb_splits,
    parse_deeppcb_annotation_text,
    verify_labels_and_classes,
)


def test_annotation_parser_formats() -> None:
    """Menguji parser format spasi (standar DeepPCB) dan format koma."""
    raw_space = "100 120 150 170 1\n200 220 250 260 6\n0 0 10 10 0\n"
    raw_comma = "100,120,150,170,1\n200,220,250,260,6\n"

    parsed_s = parse_deeppcb_annotation_text(raw_space, 640, 640)
    parsed_c = parse_deeppcb_annotation_text(raw_comma, 640, 640)

    assert len(parsed_s) == 2, "Seharusnya mengabaikan kelas 0 dan membaca 2 anotasi."
    assert parsed_s[0]["class_name"] == "open"
    assert parsed_s[1]["class_name"] == "pin-hole"
    assert parsed_s == parsed_c, "Parser spasi dan koma harus menghasilkan struktur identik."


def test_class_verification_and_subset() -> None:
    """Menguji verifikasi ketersediaan subset kelas target."""
    raw = "50 50 80 80 1\n120 120 150 150 2\n"
    anns = parse_deeppcb_annotation_text(raw, 640, 640, allowed_class_ids=[1, 2, 5])
    verif = verify_labels_and_classes(anns, selected_class_ids=[1, 2, 5], has_ground_truth=True)

    assert verif["is_valid"] is True
    assert "copper" in verif["missing_selected_classes"]
    assert len(verif["warnings"]) == 1


def test_end_to_end_paired_optimization() -> None:
    """Menguji pipeline penuh 7 tahap pada pasangan citra PCB + optimasi threshold."""
    temp_rgb, test_rgb, ann_text = generate_synthetic_pcb_sample(seed=42)
    cfg = PipelineConfig(
        threshold_mode="auto_optimize",
        optimize_metric="f1",
        open_kernel=3,
        close_kernel=5,
        min_defect_area=12,
        selected_class_ids=list(DEEPPCB_CLASSES.keys()),
    )
    res = run_pcb_inspection_pipeline(
        test_rgb=test_rgb,
        template_rgb=temp_rgb,
        annotation_text=ann_text,
        config=cfg,
    )

    assert res["eval_metrics"] is not None
    assert res["eval_metrics"]["f1"] > 0.50, f"F1-score terlalu rendah: {res['eval_metrics']['f1']}"
    assert len(res["predictions"]) >= 4, "Seharusnya mendeteksi mayoritas dari 6 cacat sintetis."
    assert res["binary_cm"].shape == (2, 2)
    assert res["multiclass_cm"].shape == (6, 6)
    assert "prototipe indikatif" in res["disclaimer"].lower()
    assert res["object_metrics"] is not None
    assert res["object_metrics"]["iou_threshold"] == 0.33


def test_official_test_split_can_disable_threshold_optimization() -> None:
    """Threshold sweep must be suppressible when the official test split is evaluated."""
    temp_rgb, test_rgb, ann_text = generate_synthetic_pcb_sample(seed=42)
    res = run_pcb_inspection_pipeline(
        test_rgb=test_rgb,
        template_rgb=temp_rgb,
        annotation_text=ann_text,
        config=PipelineConfig(allow_threshold_optimization=False),
    )

    assert res["pr_curve_df"] is None
    assert res["optimal_threshold"] == res["otsu_threshold"]
    assert res["applied_threshold"] == res["otsu_threshold"]
    assert res["eval_metrics"] is not None


def test_object_metrics_use_same_class_one_to_one_iou_matching() -> None:
    """Duplicate detections count as false positives and classes must match."""
    gt = [{"x1": 10, "y1": 10, "x2": 30, "y2": 30, "class_id": 1}]
    predictions = [
        {"x1": 10, "y1": 10, "x2": 30, "y2": 30, "pred_class_id": 1},
        {"x1": 10, "y1": 10, "x2": 30, "y2": 30, "pred_class_id": 1},
        {"x1": 10, "y1": 10, "x2": 30, "y2": 30, "pred_class_id": 2},
    ]

    metrics = compute_object_detection_metrics(predictions, gt)
    assert metrics["tp"] == 1
    assert metrics["fp"] == 2
    assert metrics["fn"] == 0
    assert metrics["precision"] == 1 / 3
    assert metrics["recall"] == 1.0


def test_class_confusion_uses_official_iou_and_unique_matches() -> None:
    gt = [{"x1": 10, "y1": 10, "x2": 30, "y2": 30, "class_id": 1}]
    predictions = [
        {"x1": 10, "y1": 10, "x2": 30, "y2": 30, "pred_class_id": 1},
        {"x1": 10, "y1": 10, "x2": 30, "y2": 30, "pred_class_id": 1},
    ]

    matrix, labels = compute_multiclass_confusion(predictions, gt, [1, 2])
    assert labels == ["open", "short"]
    assert matrix.shape == (2, 2)
    assert int(matrix.sum()) == 1
    assert matrix[0, 0] == 1


def test_deeppcb_index_loader_preserves_official_test_split() -> None:
    """The loader resolves paired images from official index stems."""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        group = root / "group00041" / "00041"
        annotations = root / "group00041" / "00041_not"
        group.mkdir(parents=True)
        annotations.mkdir(parents=True)

        train_lines = []
        for i in range(5):
            stem = f"0004100{i}"
            train_lines.append(f"group00041/00041/{stem}.jpg group00041/00041_not/{stem}.txt")
            (group / f"{stem}_temp.jpg").touch()
            (group / f"{stem}_test.jpg").touch()
            (annotations / f"{stem}.txt").touch()

        (root / "trainval.txt").write_text("\n".join(train_lines), encoding="utf-8")
        (root / "test.txt").write_text(
            "group00041/00041/00041999.jpg group00041/00041_not/00041999.txt",
            encoding="utf-8",
        )
        (group / "00041999_temp.jpg").touch()
        (group / "00041999_test.jpg").touch()
        (annotations / "00041999.txt").touch()

        splits = load_deeppcb_splits(root, val_ratio=0.2, random_state=42)
        assert len(splits["train"]) == 4
        assert len(splits["val"]) == 1
        assert len(splits["test"]) == 1
        assert splits["test"][0]["sample_id"] == "00041999"
        assert splits["test"][0]["ann_path"].endswith("00041999.txt")


def test_single_image_mode_without_template_or_labels() -> None:
    """Menguji mode citra tunggal rekaman sendiri tanpa template dan tanpa label."""
    _, test_rgb, _ = generate_synthetic_pcb_sample(seed=7)
    cfg = PipelineConfig(threshold_mode="otsu", min_defect_area=15)
    res = run_pcb_inspection_pipeline(
        test_rgb=test_rgb,
        template_rgb=None,
        annotation_text=None,
        config=cfg,
    )

    assert res["eval_metrics"] is None
    assert res["verification"]["has_ground_truth"] is False
    assert len(res["verification"]["warnings"]) >= 1
    assert res["defect_map_overlay"].shape == (640, 640, 3)


def test_rf_classifier_training_and_inference() -> None:
    """Menguji pelatihan model Random Forest dari fitur ekstraksi dan inferensinya."""
    samples = []
    for s in [10, 20, 30, 40]:
        t_im, x_im, a_txt = generate_synthetic_pcb_sample(seed=s)
        anns = parse_deeppcb_annotation_text(a_txt, 640, 640)
        samples.append((t_im, x_im, anns))

    clf = train_rf_defect_classifier(samples)
    assert clf is not None, "RandomForestClassifier seharusnya berhasil dilatih."

    t_eval, x_eval, a_eval = generate_synthetic_pcb_sample(seed=99)
    cfg = PipelineConfig(classifier_mode="random_forest", threshold_mode="otsu")
    res = run_pcb_inspection_pipeline(
        test_rgb=x_eval,
        template_rgb=t_eval,
        annotation_text=a_eval,
        config=cfg,
        rf_classifier=clf,
    )
    assert len(res["predictions"]) >= 1


if __name__ == "__main__":
    test_annotation_parser_formats()
    print("[PASS] test_annotation_parser_formats")
    test_class_verification_and_subset()
    print("[PASS] test_class_verification_and_subset")
    test_end_to_end_paired_optimization()
    print("[PASS] test_end_to_end_paired_optimization")
    test_official_test_split_can_disable_threshold_optimization()
    print("[PASS] test_official_test_split_can_disable_threshold_optimization")
    test_object_metrics_use_same_class_one_to_one_iou_matching()
    print("[PASS] test_object_metrics_use_same_class_one_to_one_iou_matching")
    test_class_confusion_uses_official_iou_and_unique_matches()
    print("[PASS] test_class_confusion_uses_official_iou_and_unique_matches")
    test_deeppcb_index_loader_preserves_official_test_split()
    print("[PASS] test_deeppcb_index_loader_preserves_official_test_split")
    test_single_image_mode_without_template_or_labels()
    print("[PASS] test_single_image_mode_without_template_or_labels")
    test_rf_classifier_training_and_inference()
    print("[PASS] test_rf_classifier_training_and_inference")
    print("\nSemua pengujian pipeline dan validasi berjalan sukses!")
    