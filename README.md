# Comparative Objective Weighting and Compromise Multi-Criteria Optimization Framework with Sensitivity and Rank Reversal Analysis for Strategic Digital Business Decisions

Repositori resmi ini berisi dataset, kode program Python (*first-principles* tanpa ketergantungan pustaka MCDM eksternal), hasil uji statistik, grafik publikasi resolusi tinggi, dan daftar pustaka untuk mendukung keterulangan (*reproducibility*) penelitian pada artikel ilmiah berikut:

> **Comparative Objective Weighting and Compromise Multi-Criteria Optimization Framework with Sensitivity and Rank Reversal Analysis for Strategic Digital Business Decisions**  
> Adi Muhamad Muhsidi\*, Qona'ah El Hasan, Arief Surya Lesmana, Satria Abadi, Muhamad Rifaldi  
> *Department of Digital Business, Faculty of Economics and Business, Universitas Kuningan, Indonesia*  
> *Faculty of Computing and Meta-Technology, Universiti Pendidikan Sultan Idris, Malaysia*  
> Target Jurnal: *Journal of Mathematics Instruction, Social Research and Opinion* (MISRO), Applied Mathematics Track

---

## Tentang Proyek Ini (Penjelasan Singkat)

Proyek ini membangun dan menguji kerangka kerja pengambilan keputusan multi-kriteria (*Multi-Criteria Decision-Making* / MCDM) secara menyeluruh (**4 metode pembobotan objektif x 4 algoritma pemeringkatan = 16 model hibrida**) untuk pemeringkatan kelayakan kredit dan mitra bisnis digital tanpa memerlukan label pelatihan saat *scoring*:

- **4 Metode Pembobotan Objektif:** Shannon Entropy, CRITIC, MEREC, dan *Kullback–Leibler Multiplicative Geometric Consensus* (`Hybrid_Geo`) serta pembanding aritmetika (`Hybrid_Arith`).
- **4 Operator Pemeringkatan:** MOORA, MABAC, MARCOS, dan TOPSIS.
- **4 Pilar Validasi Matematis:**
  1. Kesepakatan antar-metode (`16 x 16` matriks Spearman $\rho$, Kendall $\tau$, dan Sałabun $WS$).
  2. Sensitivitas bobot (*One-At-a-Time* OAT $\pm 50\%$ dan 1.000 simulasi *Monte Carlo Dirichlet* pada $\alpha \in \{10, 50, 100\}$).
  3. Uji ketahanan pembalikan peringkat (*Rank Reversal* sekuensial dan acak 5%, 10%, 20%).
  4. Validasi eksternal tanpa label terhadap kebangkrutan aktual (`6.819` perusahaan) dibanding *10-Fold CV Logistic Regression* dan *Random Forest*.

---

## Struktur Folder

```text
data/                      Dataset UCI Taiwanese Bankruptcy Prediction (.csv) dan matriks hasil antara (.parquet, .npz)
src/                       Skrip Python analisis dari awal hingga akhir (01 sampai 06, config.py, mcdm_core.py, run_all.py)
outputs/
  figures/                 7 gambar grafik publikasi resolusi tinggi (Figure 1 sampai Figure 7)
  tables/                  Tabel hasil eksperimen, matriks korelasi 16x16, uji bootstrap, dan run_manifest.json
qa/                        Skrip pengecekan konsistensi dan uji sensitivitas kriteria tambahan
references/                Berkas daftar pustaka terverifikasi (references_misro_complete.bib dan .ris)
dataset_and_design.md      Dokumentasi desain dataset, definisi 10 kriteria, dan protokol eksperimen
experiment_results_misro.md Catatan lengkap seluruh hasil empiris dan uji signifikansi
requirements.txt           Daftar pustaka Python yang digunakan (CPython 3.12.16)
```

---

## Cara Menjalankan Ulang Analisis (*Reproducible Pipeline*)

Pastikan Python (disarankan versi `3.12`) sudah terpasang. Buka terminal (**PowerShell** atau **Git Bash**) di dalam folder ini, lalu jalankan langkah berikut:

1. **Buat dan aktifkan lingkungan virtual Python (`.venv`):**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
   *(Di Git Bash: `source .venv/Scripts/activate`)*

2. **Pasang seluruh pustaka yang dibutuhkan:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Jalankan seluruh pipeline analisis (dari ingest data hingga pembuatan 7 grafik):**
   ```powershell
   python src/run_all.py
   ```

   Seluruh tabel (`.csv`, `.json`) di `outputs/tables/` dan grafik (`.png`) di `outputs/figures/` akan dibuat ulang secara deterministik (`random_state = 42`).

---

## Sumber Data & Lisensi

- **Dataset:** *UCI Taiwanese Bankruptcy Prediction* (UCI ML Repository ID `572`, DOI: [`10.24432/C5004D`](https://doi.org/10.24432/C5004D), lisensi **CC BY 4.0**), `6.819` perusahaan dengan `220` kasus kebangkrutan (`3,23%`).
- **Catatan Keamanan GitHub:** Seluruh berkas berukuran di bawah batas 100 MB GitHub (total ~17 MB; berkas terbesar `data/taiwanese_bankruptcy.csv` berukuran ~10,9 MB).
