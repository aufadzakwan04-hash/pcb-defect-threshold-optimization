# Optimasi Threshold untuk Deteksi Cacat PCB

Prototipe Streamlit untuk membandingkan citra PCB uji dengan template referensi,
menyegmentasikan perbedaan menggunakan threshold Otsu/threshold sweep dan
morfologi, mengekstrak fitur komponen, lalu mengklasifikasikan serta mengevaluasi
cacat.

> **Batasan penting:** aplikasi ini hanya prototipe indikatif untuk riset dan
> pembelajaran, bukan alat inspeksi tersertifikasi atau standar produksi.

## Dataset dan penggunaan

Proyek ini mengikuti format dataset [DeepPCB](https://github.com/tangsanli5201/DeepPCB):

- 1.500 pasangan citra template bersih dan citra uji yang telah disejajarkan,
  umumnya berukuran 640 × 640.
- Enam kelas: `open`, `short`, `mousebite`, `spur`, `copper` (spurious copper),
  dan `pin-hole`. ID kelas 1–6; ID 0 adalah background dan tidak digunakan.
- Anotasi adalah bounding box `x1,y1,x2,y2,type`, bukan pixel-mask.
- `trainval.txt` berisi 1.000 sampel dan `test.txt` berisi 500 sampel. Aplikasi
  membagi `trainval.txt` deterministik menjadi 80% train dan 20% validation;
  test resmi tetap terpisah.
- Repositori DeepPCB menyatakan dataset hanya untuk tujuan riset. Periksa
  ketentuan terbaru dan minta izin pemilik jika diperlukan, terutama sebelum
  redistribusi atau penggunaan komersial. Pendaftaran yang disebut untuk skrip
  evaluasi benchmark di README DeepPCB adalah layanan eksternal; aplikasi ini
  tidak memerlukannya.

Unduh atau clone repositori DeepPCB, lalu pastikan folder `PCBData` di dalamnya
memuat `trainval.txt`, `test.txt`, file pasangan `*_temp.jpg`/`*_test.jpg`,
serta file anotasi `.txt` yang dirujuk index. Folder dataset tidak perlu
disalin ke proyek ini; nanti berikan path ke folder `PCBData`.

## Instalasi

Gunakan Python 3.9 atau lebih baru. Dari folder proyek:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Jika PowerShell melarang aktivasi environment, jalankan perintah `python -m pip`
dengan interpreter virtual environment secara langsung:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Menjalankan dashboard

```powershell
streamlit run app.py
```

Pilih sumber data di sidebar:

1. **Dataset DeepPCB Lokal** lalu masukkan path folder `PCBData`, pilih split,
   dan pilih sampel. Split `test` tidak dipakai untuk threshold sweep; saat
   mengevaluasi test, mode otomatis menerapkan threshold Otsu.
2. **Unggah citra mandiri** dalam JPG/PNG. Unggah template jika tersedia;
   anotasi `.txt` atau mask ground-truth bersifat opsional.

Pilih subset kelas, classifier heuristik atau Random Forest, lalu atur metode
threshold, filter, morfologi, dan luas minimum. Random Forest dapat dilatih dari
sampel train dengan tombol **Latih Model Klasifikasi**. Dashboard menampilkan
citra hasil proses, heatmap/peta cacat, fitur dan prediksi, evaluasi, histori,
serta ekspor CSV/JSON/HTML.

Threshold otomatis pada sampel berlabel melakukan sweep terhadap label sampel
aktif. Ini berguna untuk eksperimen, tetapi bukan estimasi performa independen;
gunakan split validation untuk eksperimen threshold dan simpan split test untuk
pelaporan akhir.

## Alur metode

1. Baca citra uji dan (bila tersedia) template yang sejajar.
2. Resize ke 640 × 640 dan normalkan pencahayaan.
3. Terapkan filter, hitung peta selisih, lalu threshold Otsu, manual, offset,
   atau sweep threshold; bersihkan mask dengan opening/closing.
4. Ekstrak komponen terhubung dan fitur geometri/intensitas.
5. Klasifikasikan komponen dengan heuristic atau Random Forest.
6. Visualisasikan mask, bounding box, kelas, dan heatmap.
7. Evaluasi label yang tersedia serta ekspor hasil.

Karena DeepPCB hanya menyediakan bounding box, nilai precision/recall/F1 pada
mask dashboard adalah **proxy mask-vs-kotak**, bukan evaluasi pixel-mask sejati.
Metrik deteksi objek terpisah menggunakan pencocokan one-to-one, kelas yang
sama, dan IoU >= 0,33 sebagaimana kriteria DeepPCB. Untuk citra tanpa label,
metrik evaluasi tidak dihitung.

## Tes

```powershell
python test_pipeline.py
```
