"""
app.py
Dashboard Web Streamlit: Optimasi Threshold untuk Deteksi Cacat PCB
Jalankan dengan perintah: streamlit run app.py
"""

from __future__ import annotations

import datetime as dt
import io
import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from pcb_pipeline import (
    PipelineConfig,
    run_pcb_inspection_pipeline,
    train_rf_defect_classifier,
)
from prepare_deeppcb import (
    CLASS_NAME_TO_ID,
    DEEPPCB_CLASSES,
    load_deeppcb_splits,
    parse_deeppcb_annotation_file,
)

st.set_page_config(
    page_title="Optimasi Threshold Deteksi Cacat PCB",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inisialisasi Session State
if "test_history" not in st.session_state:
    st.session_state["test_history"] = []
if "rf_model" not in st.session_state:
    st.session_state["rf_model"] = None
if "rf_status" not in st.session_state:
    st.session_state["rf_status"] = "Belum dilatih (menggunakan Heuristic Classifier)"


def load_uploaded_image_rgb(uploaded_file) -> Optional[np.ndarray]:
    if uploaded_file is None:
        return None
    image = Image.open(uploaded_file).convert("RGB")
    return np.array(image, dtype=np.uint8)


def build_html_report(result: Dict, sample_name: str, cfg: PipelineConfig) -> str:
    metrics = result.get("eval_metrics") or {}
    preds = result.get("predictions") or []
    verif = result.get("verification") or {}

    rows_html = ""
    for p in preds:
        rows_html += (
            f"<tr><td>{p['defect_id']}</td><td>{p['pred_class_name']}</td>"
            f"<td>({p['x1']}, {p['y1']}) - ({p['x2']}, {p['y2']})</td>"
            f"<td>{p['area']} px</td><td>{p['circularity']}</td>"
            f"<td>{p['confidence']:.3f}</td></tr>"
        )
    if not rows_html:
        rows_html = "<tr><td colspan='6'>Tidak ada cacat terdeteksi pada threshold aktif.</td></tr>"

    pr_auc_html = (
        f"<li><b>PR-AUC mask:</b> {metrics['pr_auc']:.4f}</li>"
        if "pr_auc" in metrics
        else "<li><b>PR-AUC mask:</b> Tidak dihitung (threshold sweep nonaktif).</li>"
    )
    metrics_html = (
        f"<ul>"
        f"<li><b>Otsu Threshold Dasar:</b> {result['otsu_threshold']}</li>"
        f"<li><b>Threshold dari optimasi:</b> {result['optimal_threshold']}</li>"
        f"<li><b>Threshold Aktif Diterapkan:</b> {result['applied_threshold']}</li>"
        f"<li><b>Sweep threshold diizinkan:</b> {'Ya' if cfg.allow_threshold_optimization else 'Tidak (split test resmi)'}</li>"
        f"<li><b>Precision mask-vs-kotak (proxy):</b> {metrics.get('precision', 0.0):.4f}</li>"
        f"<li><b>Recall mask-vs-kotak (proxy):</b> {metrics.get('recall', 0.0):.4f}</li>"
        f"<li><b>F1 mask-vs-kotak (proxy):</b> {metrics.get('f1', 0.0):.4f}</li>"
        f"<li><b>IoU mask-vs-kotak (proxy):</b> {metrics.get('iou', 0.0):.4f}</li>"
        f"{pr_auc_html}"
        f"</ul>"
        if metrics
        else "<p>Evaluasi Precision-Recall tidak dihitung karena ground-truth tidak tersedia.</p>"
    )
    object_metrics = result.get("object_metrics")
    if object_metrics:
        metrics_html += (
            "<h3>Metrik Deteksi Objek DeepPCB (IoU kelas-sama >= 0,33)</h3><ul>"
            f"<li>TP / FP / FN: {object_metrics['tp']} / {object_metrics['fp']} / {object_metrics['fn']}</li>"
            f"<li>Precision / Recall / F1: {object_metrics['precision']:.4f} / "
            f"{object_metrics['recall']:.4f} / {object_metrics['f1']:.4f}</li>"
            "</ul>"
        )

    return f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<title>Laporan Deteksi Cacat PCB - {sample_name}</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 28px; color: #1f2937; }}
  h1, h2 {{ color: #111827; }}
  .banner {{ background: #fef3c7; border-left: 5px solid #d97706; padding: 12px 16px; margin-bottom: 20px; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 12px; }}
  th, td {{ border: 1px solid #d1d5db; padding: 8px; text-align: left; font-size: 13px; }}
  th {{ background: #f3f4f6; }}
</style>
</head>
<body>
  <h1>Laporan Pengujian: Optimasi Threshold Deteksi Cacat PCB</h1>
  <p><b>Waktu Cetak:</b> {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | <b>Sampel:</b> {sample_name}</p>
  <div class="banner">
    <b>Peringatan Kepatuhan:</b> {result['disclaimer']}
  </div>
  <h2>1. Parameter Konfigurasi Pipeline</h2>
  <ul>
    <li><b>Mode Threshold:</b> {cfg.threshold_mode} (Metrik Target: {cfg.optimize_metric.upper()})</li>
    <li><b>Filtering:</b> {cfg.filter_type} (kernel {cfg.filter_kernel}x{cfg.filter_kernel})</li>
    <li><b>Morfologi:</b> {cfg.morph_shape} | Opening={cfg.open_kernel} | Closing={cfg.close_kernel} | Iterasi={cfg.morph_iterations}</li>
    <li><b>Subset Kelas Target:</b> {', '.join(verif.get('selected_classes', []))}</li>
  </ul>
  <h2>2. Hasil Optimasi Threshold & Evaluasi Kuantitatif</h2>
  {metrics_html}
  <h2>3. Daftar Cacat Terdeteksi ({len(preds)} objek)</h2>
  <table>
    <thead>
      <tr><th>ID</th><th>Kelas Cacat</th><th>Bounding Box</th><th>Luas</th><th>Circularity</th><th>Confidence</th></tr>
    </thead>
    <tbody>{rows_html}</tbody>
  </table>
</body>
</html>"""


# ==============================================================================
# HEADER & CATATAN KEPATUHAN
# ==============================================================================
st.title("Optimasi Threshold untuk Deteksi Cacat PCB")
st.caption(
    "Pipeline: Input Citra → Resize & Normalisasi → Filtering & Segmentasi (Otsu + Morfologi) → "
    "Ekstraksi Fitur → Klasifikasi → Evaluasi Precision-Recall & Visualisasi"
)
st.warning(
    "**Catatan Kepatuhan:** Sistem ini merupakan **prototipe indikatif** berbasis riset "
    "(dataset DeepPCB) untuk inspeksi visual awal dan **bukan sertifikasi kelayakan alat atau standar produksi**."
)

# ==============================================================================
# SIDEBAR: INPUT DATA & KONFIGURASI PIPELINE
# ==============================================================================
with st.sidebar:
    st.header("1. Sumber Data & Input Citra")
    data_source = st.radio(
        "Pilih Sumber Citra:",
        options=[
            "Dataset DeepPCB Lokal (PCBData)",
            "Unggah Citra Mandiri (JPG/PNG)",
        ],
    )

    test_rgb: Optional[np.ndarray] = None
    template_rgb: Optional[np.ndarray] = None
    annotation_text: Optional[str] = None
    gt_mask_img: Optional[np.ndarray] = None
    is_official_test_split = False
    sample_name = "sampel_pcb"

    if data_source == "Dataset DeepPCB Lokal (PCBData)":
        pcbdata_path = st.text_input("Path Folder PCBData", value="PCBData")
        split_choice = st.selectbox("Pilih Split Dataset", options=["val", "test", "train"])
        is_official_test_split = split_choice == "test"
        try:
            splits = load_deeppcb_splits(pcbdata_path)
            items = splits[split_choice]
            st.success(
                f"Dataset ditemukan: Train={len(splits['train'])}, "
                f"Val={len(splits['val'])}, Test={len(splits['test'])}"
            )
            sample_ids = [it["sample_id"] for it in items]
            chosen_id = st.selectbox(f"Pilih Sampel ({split_choice})", options=sample_ids)
            chosen_item = next(it for it in items if it["sample_id"] == chosen_id)
            sample_name = f"{split_choice}_{chosen_id}"

            test_rgb = np.array(Image.open(chosen_item["test_path"]).convert("RGB"))
            template_rgb = np.array(Image.open(chosen_item["temp_path"]).convert("RGB"))
            if chosen_item["ann_path"] and Path(chosen_item["ann_path"]).exists():
                annotation_text = Path(chosen_item["ann_path"]).read_text(encoding="utf-8")

            # Opsi melatih Random Forest menggunakan sampel dari split 'train'
            if st.button("Latih Model Klasifikasi (25 Sampel Train)"):
                train_subset = []
                for tr_it in splits["train"][:25]:
                    t_im = np.array(Image.open(tr_it["temp_path"]).convert("RGB"))
                    x_im = np.array(Image.open(tr_it["test_path"]).convert("RGB"))
                    anns = (
                        parse_deeppcb_annotation_file(tr_it["ann_path"])
                        if tr_it["ann_path"]
                        else []
                    )
                    train_subset.append((t_im, x_im, anns))
                clf = train_rf_defect_classifier(train_subset)
                if clf is not None:
                    st.session_state["rf_model"] = clf
                    st.session_state["rf_status"] = "Random Forest terlatih (25 sampel train)"
                    st.success("Model Random Forest berhasil dilatih.")
                else:
                    st.warning("Sampel kelas belum cukup untuk melatih RF; tetap gunakan Heuristic.")
        except Exception as exc:
            st.error(f"Gagal memuat folder DeepPCB: {exc}")

    else:
        up_test = st.file_uploader("Unggah Citra Uji PCB (JPG/PNG) [Wajib]", type=["jpg", "jpeg", "png"])
        up_temp = st.file_uploader("Unggah Citra Template Referensi (Opsional)", type=["jpg", "jpeg", "png"])
        up_ann = st.file_uploader("Unggah Label Anotasi DeepPCB (.txt) (Opsional)", type=["txt"])
        up_mask = st.file_uploader("Unggah Ground-Truth Mask (.png/.jpg) (Opsional)", type=["png", "jpg", "jpeg"])

        if up_test is not None:
            test_rgb = load_uploaded_image_rgb(up_test)
            sample_name = Path(up_test.name).stem
        if up_temp is not None:
            template_rgb = load_uploaded_image_rgb(up_temp)
        if up_ann is not None:
            annotation_text = up_ann.read().decode("utf-8", errors="ignore")
        if up_mask is not None:
            gt_mask_img = load_uploaded_image_rgb(up_mask)

    st.divider()
    st.header("2. Filter Kelas & Model")
    all_class_names = list(DEEPPCB_CLASSES.values())
    selected_names = st.multiselect(
        "Subset Kelas Cacat Target (sesuai judul):",
        options=all_class_names,
        default=all_class_names,
    )
    selected_class_ids = [CLASS_NAME_TO_ID[n] for n in selected_names] or list(DEEPPCB_CLASSES.keys())

    clf_choice = st.selectbox(
        "Metode Klasifikasi Cacat:",
        options=["heuristic", "random_forest"],
        format_func=lambda x: "Heuristic Morfologi PCB" if x == "heuristic" else "Supervised Random Forest",
    )
    st.caption(f"Status model: {st.session_state['rf_status']}")

    st.divider()
    st.header("3. Optimasi Threshold & Morfologi")
    threshold_mode = st.selectbox(
        "Mode Penentuan Threshold:",
        options=["auto_optimize", "otsu", "otsu_offset", "manual"],
        format_func=lambda m: {
            "auto_optimize": "Optimasi Otomatis (Precision-Recall Sweep)",
            "otsu": "Otsu Otomatis Murni",
            "otsu_offset": "Otsu + Offset Koreksi",
            "manual": "Threshold Manual",
        }[m],
    )

    optimize_metric = st.selectbox(
        "Metrik Target Optimasi:",
        options=["f1", "iou", "precision", "recall"],
        format_func=lambda x: x.upper(),
    )
    if is_official_test_split:
        st.info(
            "Split test resmi tidak digunakan untuk optimasi threshold. "
            "Mode optimasi otomatis akan memakai threshold Otsu pada split ini."
        )
    elif threshold_mode == "auto_optimize":
        st.caption(
            "Sweep threshold pada sampel aktif bersifat eksploratif; jangan gunakan "
            "metrik sampel yang sama sebagai estimasi performa test independen."
        )
    otsu_offset = st.slider("Offset Threshold dari Otsu", -60, 60, 0, step=1)
    manual_threshold = st.slider("Nilai Threshold Manual", 5, 250, 45, step=1)

    filter_type = st.selectbox("Filter Reduksi Noise:", options=["gaussian", "median", "none"])
    filter_kernel = st.select_slider("Kernel Filter:", options=[1, 3, 5, 7], value=3)
    morph_shape = st.selectbox("Structuring Element:", options=["ellipse", "rect"])
    open_kernel = st.select_slider("Kernel Opening (Hapus Noise):", options=[1, 3, 5, 7], value=3)
    close_kernel = st.select_slider("Kernel Closing (Gabung Celah):", options=[1, 3, 5, 7, 9], value=5)
    morph_iterations = st.slider("Iterasi Morfologi:", 1, 3, 1)
    min_defect_area = st.slider("Luas Minimum Cacat (piksel):", 4, 200, 16, step=2)

# ==============================================================================
# EKSEKUSI PIPELINE UTAMA
# ==============================================================================
if test_rgb is None:
    st.info("Silakan unggah citra uji PCB (JPG/PNG) pada panel samping kiri untuk memulai analisis.")
    st.stop()

cfg = PipelineConfig(
    target_size=640,
    normalize_illumination=True,
    filter_type=filter_type,
    filter_kernel=int(filter_kernel),
    threshold_mode=threshold_mode,
    otsu_offset=int(otsu_offset),
    manual_threshold=int(manual_threshold),
    optimize_metric=optimize_metric,
    allow_threshold_optimization=not is_official_test_split,
    morph_shape=morph_shape,
    open_kernel=int(open_kernel),
    close_kernel=int(close_kernel),
    morph_iterations=int(morph_iterations),
    min_defect_area=int(min_defect_area),
    selected_class_ids=selected_class_ids,
    classifier_mode=clf_choice,
)

result = run_pcb_inspection_pipeline(
    test_rgb=test_rgb,
    template_rgb=template_rgb,
    annotation_text=annotation_text,
    gt_mask_img=gt_mask_img,
    config=cfg,
    rf_classifier=st.session_state["rf_model"],
)

# Tampilkan peringatan verifikasi label/kelas jika ada
for warn_msg in result["verification"]["warnings"]:
    st.warning(warn_msg)

# ==============================================================================
# RINGKASAN KPI UTAMA (THRESHOLD & METRIK)
# ==============================================================================
m = result["eval_metrics"]
col_k1, col_k2, col_k3, col_k4, col_k5, col_k6, col_k7 = st.columns(7)
col_k1.metric("Threshold Otsu", f"{result['otsu_threshold']}")
col_k2.metric(
    "Threshold Optimal",
    f"{result['optimal_threshold']}",
    delta=f"{result['optimal_threshold'] - result['otsu_threshold']:+d} vs Otsu",
)
col_k3.metric("Threshold Aktif", f"{result['applied_threshold']}")
col_k4.metric("Cacat Terdeteksi", f"{len(result['predictions'])} objek")
col_k5.metric("Precision mask*", f"{m['precision']:.3f}" if m else "N/A")
col_k6.metric("Recall mask*", f"{m['recall']:.3f}" if m else "N/A")
obj_m = result["object_metrics"]
col_k7.metric("F1 objek (IoU 0,33)", f"{obj_m['f1']:.3f}" if obj_m else "N/A")
st.caption(
    "*Metrik mask membandingkan segmentasi dengan bounding box yang diisi penuh "
    "(proxy, bukan pixel mask ground-truth)."
)

# Tombol simpan ke histori pengujian
if st.button("Simpan Hasil ke Histori Pengujian"):
    st.session_state["test_history"].append(
        {
            "waktu": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "sampel": sample_name,
            "mode_threshold": cfg.threshold_mode,
            "t_otsu": result["otsu_threshold"],
            "t_optimal": result["optimal_threshold"],
            "t_aktif": result["applied_threshold"],
            "jumlah_cacat": len(result["predictions"]),
            "precision": round(m["precision"], 4) if m else None,
            "recall": round(m["recall"], 4) if m else None,
            "f1_score": round(m["f1"], 4) if m else None,
            "iou": round(m["iou"], 4) if m else None,
            "object_precision": round(obj_m["precision"], 4) if obj_m else None,
            "object_recall": round(obj_m["recall"], 4) if obj_m else None,
            "object_f1": round(obj_m["f1"], 4) if obj_m else None,
        }
    )
    st.success("Sesi pengujian berhasil dicatat ke riwayat.")

# ==============================================================================
# TABS VISUALISASI & EVALUASI
# ==============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1. Citra Asli vs Proses",
        "2. Peta Cacat & Heatmap",
        "3. Prediksi & Ekstraksi Fitur",
        "4. Precision-Recall & Confusion Matrix",
        "5. Histori & Ekspor Laporan",
    ]
)

with tab1:
    st.subheader("Perbandingan Tahapan Pengolahan Citra")
    c1, c2, c3 = st.columns(3)
    c1.image(result["test_resized"], caption="Citra Uji PCB (Resized 640×640)", use_container_width=True)
    c2.image(
        result["temp_resized"],
        caption="Citra Template / Referensi Latar",
        use_container_width=True,
    )
    c3.image(result["diff_map"], caption="Peta Selisih (Filtered Difference Map)", use_container_width=True)

    c4, c5, c6 = st.columns(3)
    c4.image(
        result["raw_binary_mask"],
        caption=f"Mask Biner Awal (Threshold = {result['applied_threshold']})",
        use_container_width=True,
    )
    c5.image(
        result["morphed_mask"],
        caption="Mask Pasca-Operasi Morfologi (Open + Close)",
        use_container_width=True,
    )
    if result["gt_binary_mask"] is not None:
        c6.image(
            result["gt_binary_mask"],
            caption="Mask ground-truth berbasis bounding box (proxy)",
            use_container_width=True,
        )
    else:
        c6.image(result["final_mask"], caption="Mask Cacat Final (Terfilter Area)", use_container_width=True)

with tab2:
    st.subheader("Peta Cacat (Defect Map) dan Heatmap Intensitas")
    h1, h2 = st.columns(2)
    h1.image(
        result["defect_map_overlay"],
        caption="Peta Cacat Terdeteksi (Bounding Box & Kelas)",
        use_container_width=True,
    )
    h2.image(
        result["heatmap_overlay"],
        caption="Heatmap Intensitas Anomali / Selisih",
        use_container_width=True,
    )

with tab3:
    st.subheader("Hasil Prediksi & Tabel Ekstraksi Fitur Kontur")
    if result["predictions"]:
        df_preds = pd.DataFrame(result["predictions"])
        display_cols = [
            "defect_id",
            "pred_class_name",
            "x1",
            "y1",
            "x2",
            "y2",
            "area",
            "aspect_ratio",
            "circularity",
            "solidity",
            "mean_diff",
            "confidence",
        ]
        st.dataframe(df_preds[display_cols], use_container_width=True)
    else:
        st.info("Tidak ada objek cacat yang lolos ambang threshold dan filter area minimum.")

    with st.expander("Detail Verifikasi Label & Distribusi Kelas"):
        st.json(result["verification"])

with tab4:
    st.subheader("Evaluasi Kurva Precision-Recall & Confusion Matrix")
    if result["object_metrics"] is not None:
        obj_m = result["object_metrics"]
        st.markdown(
            f"**Evaluasi objek DeepPCB (IoU kelas-sama >= 0,33):** "
            f"TP={obj_m['tp']}, FP={obj_m['fp']}, FN={obj_m['fn']} · "
            f"Precision={obj_m['precision']:.3f}, Recall={obj_m['recall']:.3f}, "
            f"F1={obj_m['f1']:.3f}"
        )
    if result["pr_curve_df"] is not None and m is not None:
        col_pr1, col_pr2 = st.columns(2)

        with col_pr1:
            fig_pr, ax_pr = plt.subplots(figsize=(6, 4.2))
            df_pr = result["pr_curve_df"]
            ax_pr.plot(df_pr["recall"], df_pr["precision"], label=f"PR Curve (AUC = {m['pr_auc']:.3f})", lw=2)
            ax_pr.scatter([m["recall"]], [m["precision"]], color="red", s=70, zorder=5, label=f"Aktif (T={result['applied_threshold']})")
            ax_pr.set_xlabel("Recall")
            ax_pr.set_ylabel("Precision")
            ax_pr.set_title("Kurva Precision-Recall")
            ax_pr.set_xlim(0, 1.02)
            ax_pr.set_ylim(0, 1.05)
            ax_pr.grid(True, linestyle="--", alpha=0.5)
            ax_pr.legend()
            st.pyplot(fig_pr)
            plt.close(fig_pr)

        with col_pr2:
            fig_th, ax_th = plt.subplots(figsize=(6, 4.2))
            ax_th.plot(df_pr["threshold"], df_pr["precision"], label="Precision", lw=1.8)
            ax_th.plot(df_pr["threshold"], df_pr["recall"], label="Recall", lw=1.8)
            ax_th.plot(df_pr["threshold"], df_pr["f1"], label="F1-Score", lw=2.2)
            ax_th.axvline(result["otsu_threshold"], color="gray", linestyle="--", label=f"Otsu ({result['otsu_threshold']})")
            ax_th.axvline(result["optimal_threshold"], color="green", linestyle="-.", label=f"Optimal ({result['optimal_threshold']})")
            ax_th.set_xlabel("Nilai Threshold")
            ax_th.set_ylabel("Skor Metrik")
            ax_th.set_title("Sensitivitas Metrik terhadap Perubahan Threshold")
            ax_th.set_ylim(0, 1.05)
            ax_th.grid(True, linestyle="--", alpha=0.5)
            ax_th.legend(fontsize=8)
            st.pyplot(fig_th)
            plt.close(fig_th)

    elif m is not None:
        st.info(
            "Kurva threshold PR tidak ditampilkan karena threshold sweep dinonaktifkan "
            "untuk split test resmi."
        )
    else:
        st.info(
            "Kurva PR dan confusion matrix membutuhkan label anotasi atau ground-truth mask."
        )

    if m is not None:
        st.divider()
        cm_col1, cm_col2 = st.columns(2)
        with cm_col1:
            st.markdown("**Binary Confusion Matrix (mask-vs-kotak proxy)**")
            cm_bin = result["binary_cm"]
            df_cm_bin = pd.DataFrame(
                cm_bin,
                index=["Aktual: Normal (0)", "Aktual: Cacat (1)"],
                columns=["Prediksi: Normal (0)", "Prediksi: Cacat (1)"],
            )
            st.dataframe(df_cm_bin, use_container_width=True)

        with cm_col2:
            st.markdown("**Multi-Class Confusion Matrix (Klasifikasi Objek Cacat)**")
            cm_mc = result["multiclass_cm"]
            mc_labels = result["multiclass_labels"]
            df_cm_mc = pd.DataFrame(
                cm_mc,
                index=[f"Aktual: {lbl}" for lbl in mc_labels],
                columns=[f"Pred: {lbl}" for lbl in mc_labels],
            )
            st.dataframe(df_cm_mc, use_container_width=True)

with tab5:
    st.subheader("Histori Pengujian & Ekspor Laporan")
    if st.session_state["test_history"]:
        df_hist = pd.DataFrame(st.session_state["test_history"])
        st.dataframe(df_hist, use_container_width=True)
        hist_csv = df_hist.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Unduh Histori Pengujian (CSV)",
            data=hist_csv,
            file_name="histori_pengujian_pcb.csv",
            mime="text/csv",
        )
    else:
        st.caption("Belum ada sesi yang disimpan. Klik tombol 'Simpan Hasil ke Histori Pengujian' di atas.")

    st.divider()
    st.markdown("**Ekspor Laporan Pengujian Aktif**")
    exp1, exp2, exp3 = st.columns(3)

    # 1. Ekspor CSV Deteksi
    df_export = pd.DataFrame(result["predictions"]) if result["predictions"] else pd.DataFrame()
    exp1.download_button(
        "Unduh Tabel Deteksi (CSV)",
        data=df_export.to_csv(index=False).encode("utf-8"),
        file_name=f"deteksi_pcb_{sample_name}.csv",
        mime="text/csv",
    )

    # 2. Ekspor JSON Lengkap
    json_payload = {
        "sampel": sample_name,
        "otsu_threshold": result["otsu_threshold"],
        "optimal_threshold": result["optimal_threshold"],
        "applied_threshold": result["applied_threshold"],
        "eval_metrics": result["eval_metrics"],
        "object_metrics": result["object_metrics"],
        "threshold_optimization_enabled": cfg.allow_threshold_optimization,
        "verification": result["verification"],
        "predictions": result["predictions"],
        "disclaimer": result["disclaimer"],
    }
    exp2.download_button(
        "Unduh Hasil & Metrik (JSON)",
        data=json.dumps(json_payload, indent=2).encode("utf-8"),
        file_name=f"laporan_pcb_{sample_name}.json",
        mime="application/json",
    )

    # 3. Ekspor Laporan HTML Siap Cetak
    html_report = build_html_report(result, sample_name, cfg)
    exp3.download_button(
        "Unduh Laporan Lengkap (HTML)",
        data=html_report.encode("utf-8"),
        file_name=f"laporan_pcb_{sample_name}.html",
        mime="text/html",
    )