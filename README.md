# Comparative Objective Weighting and Compromise Multi-Criteria Optimization Framework with Sensitivity and Rank Reversal Analysis for Strategic Digital Business Decisions

Repositori reproduktibilitas resmi yang memuat dataset, implementasi Python *first-principles* (tanpa pustaka kotak hitam MCDM), tabel hasil uji statistik, tujuh figur publikasi resolusi tinggi (`300 DPI`), skrip audit, dan daftar pustaka terverifikasi untuk artikel ilmiah pada jurnal **Operations Research and Decisions (ORD)** ([www.ord.pwr.edu.pl](https://www.ord.pwr.edu.pl)), Wrocław University of Science and Technology:

> **Comparative Objective Weighting and Compromise Multi-Criteria Optimization Framework with Sensitivity and Rank Reversal Analysis for Strategic Digital Business Decisions**  
> **Adi Muhamad Muhsidi*** (ORCID: [0009-0000-7024-9942](https://orcid.org/0009-0000-7024-9942), `adi.muhamad@uniku.ac.id`)  
> *Department of Digital Business, Faculty of Economics and Business, Universitas Kuningan, Indonesia*  
> **Fahmi Yusuf** (ORCID: [0000-0002-6535-9650](https://orcid.org/0000-0002-6535-9650), `fahmionline@uniku.ac.id`)  
> *Department of Information Systems, Faculty of Computer Science, Universitas Kuningan, Indonesia*  
> **Satria Abadi** (ORCID: [0000-0001-7355-9428](https://orcid.org/0000-0001-7355-9428), `satriaabadi@meta.upsi.edu.my`)  
> *Faculty of Computing and Meta-Technology, Universiti Pendidikan Sultan Idris, Malaysia*  
> **Kata Kunci:** `Bankruptcy Prediction, CRITIC, Digital Financial Services, MABAC, Mathematical Stability`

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

## Struktur Repositori

```text
data/                          Dataset UCI Taiwanese Bankruptcy Prediction (.csv), matriks siap pakai (.npz), dan skor (.parquet)
src/                           Skrip analisis aljabar modular (config.py, mcdm_core.py, 01..06, run_all.py)
outputs/
  figures/                     Tujuh figur publikasi resolusi tinggi 300 DPI (fig1..fig7.png)
  tables/                      Tabel hasil eksperimen (.csv), uji signifikansi, timing (.json), dan run_manifest.json
qa/                            Skrip audit konsistensi (qa_audit.py) dan uji sensitivitas kriteria awal (original_criteria_robustness.py)
references/                    Daftar pustaka terverifikasi ORD (30 entri ber-DOI: references_ord_complete.bib dan .ris)
dataset_and_design.md          Dokumentasi desain dataset, definisi 10 kriteria kontinu, dan formulasi matematis
experiment_results_ord.md      Laporan lengkap seluruh hasil empiris dan uji signifikansi untuk ORD
requirements.txt               Daftar dependensi Python terkunci (CPython 3.12.16)
```

---

## Cara Menjalankan dan Mereproduksi Pipeline

Teruji pada Python `3.12.16` dengan `RANDOM_STATE = 42`. Buka terminal di folder root repositori, lalu jalankan langkah berikut:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/run_all.py
```

Pada sistem Linux/macOS dengan *bash*, aktifkan lingkungan virtual melalui `source .venv/bin/activate` sebelum memasang dependensi dan menjalankan `python src/run_all.py`. Untuk menjalankan audit konsistensi repositori dan uji sensitivitas kriteria awal, jalankan:

```powershell
python qa/qa_audit.py
python qa/original_criteria_robustness.py
```

Seluruh tabel (`.csv`, `.json`) di `outputs/tables/` dan tujuh grafik (`.png`) di `outputs/figures/` dibuat ulang secara deterministik.

---

## Sumber Data & Keterbukaan

- **Dataset:** *UCI Taiwanese Bankruptcy Prediction* (UCI ML Repository ID `572`, DOI: [`10.24432/C5004D`](https://doi.org/10.24432/C5004D), lisensi **CC BY 4.0**), `6.819` perusahaan nyata dengan `220` kasus kebangkrutan (`3,226%`) dan `0` nilai hilang; makalah rujukan asli Liang et al. (2016), *European Journal of Operational Research*, DOI: [`10.1016/j.ejor.2016.01.012`](https://doi.org/10.1016/j.ejor.2016.01.012).
- **Catatan Keamanan Ukuran Berkas GitHub:** Seluruh berkas berukuran di bawah batas `100 MB` GitHub (berkas terbesar `data/taiwanese_bankruptcy.csv` berukuran `10,93 MB` / `11.456.101` byte).
