# Comparative Objective Weighting and Compromise Multi-Criteria Optimization with Sensitivity and Rank Reversal Analysis for Digital Business

Repositori reproduktibilitas resmi yang memuat dataset, implementasi Python *first-principles* (tanpa pustaka kotak hitam MCDM), tabel hasil uji statistik, tujuh figur publikasi resolusi tinggi (`300 DPI`), skrip audit, dan daftar pustaka terverifikasi (30 referensi ber-DOI):

> **Comparative Objective Weighting and Compromise Multi-Criteria Optimization with Sensitivity and Rank Reversal Analysis for Digital Business**  
> **Adi Muhamad Muhsidi*** (ORCID: [0009-0000-7024-9942](https://orcid.org/0009-0000-7024-9942), `adi.muhamad@uniku.ac.id`)  
> *Department of Digital Business, Faculty of Economics and Business, Universitas Kuningan, Indonesia*  
> **Fahmi Yusuf** (ORCID: [0000-0002-6535-9650](https://orcid.org/0000-0002-6535-9650), `fahmionline@uniku.ac.id`)  
> *Department of Information Systems, Faculty of Computer Science, Universitas Kuningan, Indonesia*  
> **Satria Abadi** (ORCID: [0000-0001-7355-9428](https://orcid.org/0000-0001-7355-9428), `satriaabadi@meta.upsi.edu.my`)  
> *Faculty of Computing and Meta-Technology, Universiti Pendidikan Sultan Idris, Malaysia*  
> **Target Journal:** *Croatian Operational Research Review* (CRORR), ISSN `1848-9931`  
> **Keywords:** `bankruptcy prediction, digital financial services, mathematical stability, multi-criteria decision analysis, rank reversal`

---

## Ringkasan Penelitian

Penilaian kelayakan kredit dan mitra usaha pada layanan keuangan digital membutuhkan pemeringkatan kuantitatif yang transparan, bebas pelatihan ulang (*label-free at scoring*), dan tahan terhadap anomali data. Repositori ini membangun dan mengaudit kerangka kerja optimasi multi-kriteria **4 skema pembobotan objektif x 4 operator pemeringkatan kompromi = 16 model hibrida** pada **6.819 perusahaan nyata** (*UCI Taiwanese Bankruptcy Prediction*, `10` rasio keuangan kontinu terverifikasi lintas `5` pilar):

- **4 Skema Pembobotan Objektif:** Shannon Entropy, CRITIC, MEREC, dan *Multiplicative Geometric Consensus* (`Hybrid_Geo`) beserta pembanding rata-rata aritmetika (`Hybrid_Lin`).
- **4 Operator Pemeringkatan Kompromi:** MOORA, MABAC, MARCOS, dan TOPSIS, dilengkapi audit sensitivitas normalisasi silang (*Vector*, *Min-Max*, dan *Linear Max-Min Ratio*) serta uji pergeseran skala (`epsilon` dan *winsorization* `[1%, 99%]`).
- **4 Pilar Validasi Matematis & Empiris:**
  1. Kesepakatan antar-metode (`16 x 16` matriks Spearman $\rho$, Kendall $\tau$, dan Sałabun $WS$) pada panel terkontrol (`m = 50`) dan skala penuh (`m = 6.819`).
  2. Sensitivitas bobot (*One-At-a-Time* OAT $\pm 10\%$ s.d. $\pm 50\%$ dan `1.000` simulasi *Monte Carlo Dirichlet* pada $\alpha \in \{10, 50, 100\}$).
  3. Ketahanan pembalikan peringkat (*Rank Reversal*) melalui penghapusan sekuensial terburuk (`1..10` langkah) dan penghapusan acak non-Top-10 (`5%`, `10%`, `20%`, masing-masing `50` ulangan).
  4. Validasi eksternal tanpa label terhadap kebangkrutan aktual (`6.819` perusahaan, `220` kasus bangkrut) dibandingkan dengan baseline *supervised* *10-Fold CV Logistic Regression* dan *Random Forest*.

---

## Hasil Utama Terverifikasi

| Pilar / Tolok Ukur | Konfigurasi Unggulan | Hasil Terverifikasi | Berkas Sumber Tabel |
|---|---|---:|---|
| Barycenter Pembobotan (`Hybrid_Geo`) | Multiplicative Geometric Consensus | `Mean KL = 0,0909` (`0,090867` vs `0,093003` `Hybrid_Lin`, `0,118909` CRITIC, `0,199380` MEREC, `0,213375` Entropy) | `outputs/tables/weights_barycenter_optimality.csv` |
| Kesepakatan 16 Model (`m = 50` & `m = 6.819`) | Rerata 16 model / `MOORA vs MABAC` | Rerata Panel-50 `Spearman = 0,9621` (`WS = 0,9856`); `MOORA vs MABAC` `Spearman = 0,9960` (Panel-50) dan `0,9946` (`m = 6.819`) | `outputs/tables/table4a_rank_agreement_summary.csv` |
| Sensitivitas Monte Carlo Dirichlet (`alpha = 100`) | `MABAC` vs `TOPSIS` (`1.000` simulasi) | `MABAC` retensi Top-10 `94,72%` (`Spearman = 0,9917`, `WS = 0,9932`) vs `TOPSIS` `85,36%` | `outputs/tables/table5b_montecarlo_dirichlet.csv` |
| Ketahanan *Rank Reversal* (Delesi Sekuensial) | `MABAC` vs `TOPSIS` (`1..10` terburuk) | `MABAC` `100,0%` urutan eksak Top-10 (`0,156%` *pairwise reversal*) vs `TOPSIS` (`0,0%` Top-10, `2,639%` *pairwise reversal*) | `outputs/tables/table6_rank_reversal.csv` |
| Validasi Eksternal Tanpa Label (`m = 6.819`) | `CRITIC-MABAC` & `Hybrid_Geo-MABAC` | `CRITIC-MABAC` `0,9219` ROC-AUC (`95% CI: [0,9053, 0,9388]`, `PR-AUC 0,3599`, `Bottom-10% Capture 73,18%`, `Lift 7,32x`); `Hybrid_Geo-MABAC` `0,9193` ROC-AUC (setara `10-Fold LR 0,9243` dan `RF 0,9230`) | `outputs/tables/table7_external_ground_truth.csv` |
| Kecepatan Komputasi (`m = 6.819`) | Seluruh `20` kombinasi model | `0,32` hingga `1,85 ms` per model | `outputs/tables/largescale_timings_ms.json` |

---

## Visualisasi Hasil Analisis & Optimasi

### 1. Arsitektur Kerangka Kerja Hybrid MCDM & Validasi 4 Pilar

![Arsitektur Kerangka Kerja Hybrid MCDM dan Validasi 4 Pilar](outputs/figures/fig1_hybrid_mcdm_architecture.png)

Alur komparatif empat tahap memadukan `10` kriteria keuangan kontinu pada `m = 6.819` perusahaan, `4` skema pembobotan objektif (`Shannon Entropy`, `CRITIC`, `MEREC`, dan `Hybrid_Geo`), dan `4` operator kompromi (`MOORA`, `MABAC`, `MARCOS`, `TOPSIS`) untuk membentuk `16` model hibrida yang diaudit secara internal maupun eksternal tanpa label.

### 2. Distribusi Bobot Objektif & Matriks Korelasi Antar-Kriteria

![Distribusi Bobot Objektif dan Matriks Korelasi Antar-Kriteria](outputs/figures/fig2_objective_weights_and_corr.png)

Grafik batang (kiri) memperlihatkan perbedaan penekanan bobot antar-metode pada `10` kriteria (6 *benefit*, 4 *cost*) dengan `Hybrid_Geo` sebagai konsensus barycenter KL (`Mean KL = 0,0909`), sementara matriks korelasi Pearson (kanan) memetakan ketergantungan antar-rasio keuangan.

### 3. Uji Sensitivitas Bobot OAT & Simulasi Monte Carlo Dirichlet

![Uji Sensitivitas Bobot OAT dan Simulasi Monte Carlo Dirichlet](outputs/figures/fig5_weight_sensitivity_oat_mc.png)

Perturbasi bobot *One-At-a-Time* (`±10%` hingga `±50%`) dan `1.000` simulasi *Monte Carlo Dirichlet* membuktikan bahwa `MABAC`, `MOORA`, dan `MARCOS` mempertahankan stabilitas korelasi peringkat jauh lebih tinggi dibanding `TOPSIS` pada ketidakpastian bobot tinggi (`alpha = 10`) maupun moderat (`alpha = 50`).

### 4. Analisis Ketahanan Pembalikan Peringkat (*Rank Reversal*)

![Analisis Ketahanan Pembalikan Peringkat antar Operator MCDM](outputs/figures/fig6_rank_reversal_robustness.png)

Pada penghapusan sekuensial terburuk (`1..10` langkah) serta penghapusan acak (`5%`, `10%`, `20%`), `MABAC` mempertahankan `100,0%` urutan eksak Top-10 dengan tingkat pembalikan berpasangan hanya `0,156%`, jauh lebih tahan dibanding `TOPSIS` (`0,0%` Top-10 dan `2,639%` *pairwise reversal*).

### 5. Validasi Eksternal Kurva ROC & Gain Penangkapan Kebangkrutan

![Validasi Eksternal Kurva ROC dan Gain Penangkapan Kebangkrutan](outputs/figures/fig7_external_ground_truth_validation.png)

Evaluasi tanpa label pada `6.819` perusahaan (`220` kasus bangkrut aktual) menunjukkan `CRITIC-MABAC` (`ROC-AUC 0,9219`, `lift 7,32x`) dan `Hybrid_Geo-MABAC` (`ROC-AUC 0,9193`) menyamai kinerja model *supervised* `10-Fold CV Logistic Regression` (`0,9243`) dan `Random Forest` (`0,9230`).

**Figur pendukung lainnya di [`outputs/figures/`](outputs/figures/):** [Matriks Kesepakatan Peringkat 16 x 16 (`fig3_rank_agreement_16x16.png`)](outputs/figures/fig3_rank_agreement_16x16.png) dan [Sensitivitas Normalisasi Silang (`fig4_normalization_sensitivity.png`)](outputs/figures/fig4_normalization_sensitivity.png).

---

## Struktur Repositori

```text
data/                          Dataset UCI Taiwanese Bankruptcy Prediction (.csv), matriks siap pakai (.npz), dan skor (.parquet)
src/                           Skrip analisis aljabar modular (config.py, mcdm_core.py, 01..06, run_all.py)
outputs/
  figures/                     Tujuh figur publikasi resolusi tinggi 300 DPI (fig1..fig7.png)
  tables/                      Tabel hasil eksperimen (.csv), uji signifikansi, timing (.json), dan run_manifest.json
qa/                            Skrip audit konsistensi (qa_audit.py) dan uji sensitivitas kriteria awal (original_criteria_robustness.py)
references/                    Daftar pustaka terverifikasi (30 entri ber-DOI: references_crorr_complete.bib dan references_crorr_complete.ris)
dataset_and_design.md          Dokumentasi desain dataset, definisi 10 kriteria kontinu, dan formulasi matematis
experiment_results.md          Laporan lengkap seluruh hasil empiris dan uji signifikansi
requirements.txt               Daftar dependensi Python terkunci (CPython 3.12.16)
```

---

## Cara Menjalankan dan Mereproduksi Pipeline

Teruji pada Python `3.12.16` dengan `RANDOM_STATE = 42`. Buka terminal di folder root repositori, lalu buat serta aktifkan lingkungan virtual Python (`.venv`) sesuai terminal yang digunakan:

1. **Buat lingkungan virtual:**
   ```bash
   python -m venv .venv
   ```
   - **Git Bash (Windows):** `source .venv/Scripts/activate`
   - **Windows CMD:** `.venv\Scripts\activate.bat`
   - **Windows PowerShell:** `.venv\Scripts\Activate.ps1`
   - **Linux / macOS:** `source .venv/bin/activate`

2. **Pasang dependensi dan jalankan pipeline lengkap:**
   ```bash
   pip install -r requirements.txt
   python src/run_all.py
   ```

Untuk menjalankan audit konsistensi repositori dan uji sensitivitas kriteria awal, jalankan:

```bash
python qa/qa_audit.py
python qa/original_criteria_robustness.py
```

Seluruh tabel (`.csv`, `.json`) di `outputs/tables/` dan tujuh grafik (`.png`) di `outputs/figures/` dibuat ulang secara deterministik.

### Sinkronisasi Manual ke GitHub (Git Bash / CMD)

Untuk menyinkronkan pembaruan repositori ke GitHub secara manual melalui Git Bash atau terminal CMD:

```bash
git status
git add -A
git commit -m "Perbarui artefak eksperimen dan dokumentasi"
git push origin main
```

---

## Sumber Data & Keterbukaan

- **Dataset:** *UCI Taiwanese Bankruptcy Prediction* (UCI ML Repository ID `572`, DOI: [`10.24432/C5004D`](https://doi.org/10.24432/C5004D), lisensi **CC BY 4.0**), `6.819` perusahaan nyata dengan `220` kasus kebangkrutan (`3,226%`) dan `0` nilai hilang; makalah rujukan asli Liang et al. (2016), *European Journal of Operational Research*, DOI: [`10.1016/j.ejor.2016.01.012`](https://doi.org/10.1016/j.ejor.2016.01.012).
- **Catatan Keamanan Ukuran Berkas GitHub:** Seluruh berkas berukuran di bawah batas `100 MB` GitHub (berkas terbesar `data/taiwanese_bankruptcy.csv` berukuran `10,93 MB` / `11.456.101` byte).
