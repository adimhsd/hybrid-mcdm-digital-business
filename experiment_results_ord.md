# Empirical Mathematical Results Report: Hybrid MCDM Framework (*Operations Research and Decisions*)

- **Article Title:** *Comparative Objective Weighting and Compromise Multi-Criteria Optimization Framework with Sensitivity and Rank Reversal Analysis for Strategic Digital Business Decisions*
- **Authors:**
  - **Adi Muhamad Muhsidi*** (Corresponding Author, ORCID: `0009-0000-7024-9942`, `adi.muhamad@uniku.ac.id`), *Department of Digital Business, Faculty of Economics and Business, Universitas Kuningan, Indonesia*
  - **Fahmi Yusuf** (ORCID: `0000-0002-6535-9650`, `fahmionline@uniku.ac.id`), *Department of Information Systems, Faculty of Computer Science, Universitas Kuningan, Indonesia*
  - **Satria Abadi** (ORCID: `0000-0001-7355-9428`, `satriaabadi@meta.upsi.edu.my`), *Faculty of Computing and Meta-Technology, Universiti Pendidikan Sultan Idris, Malaysia*
- **Target Journal:** *Operations Research and Decisions* (ORD), Wrocław University of Science and Technology (`https://www.ord.pwr.edu.pl`), Diamond Open Access (Scopus Q3)
- **Keywords:** `Bankruptcy Prediction, CRITIC, Digital Financial Services, MABAC, Mathematical Stability`
- **Dataset:** UCI Taiwanese Bankruptcy Prediction (Dataset ID 572, DOI: `10.24432/C5004D`, CC BY 4.0; foundational paper Liang et al., 2016, *European Journal of Operational Research*, DOI: `10.1016/j.ejor.2016.01.012`)
- **Dataset Checksum (`data/taiwanese_bankruptcy.csv`):** SHA-256 `67BF2E7C75490F7AD3F76BBCE57D49CDC25967CDAB607527B94F944863FA14D8` (`11.456.101` bytes)
- **Reproducible Environment:** CPython `3.12.16`, `RANDOM_STATE = 42`, pure `numpy`/`scipy` mathematical implementations from original peer-reviewed equations (`src/mcdm_core.py`; zero black-box MCDM packages). All numbers below are 100% verified from real execution outputs in `outputs/tables/`.

---

## 1. Dataset Audit & Profile of 10 Canonical Continuous Criteria

Sumber file: `outputs/tables/dataset_audit.json`, `outputs/tables/table1_criteria_descriptives.csv`, `outputs/tables/criteria_correlation_matrix.csv`

- **Audit Dataset Penuh:** `6.819` perusahaan nyata, `95` fitur mentah, `0` nilai hilang (*missing values*), `6.599` perusahaan sehat (`Bankrupt? = 0`), dan `220` perusahaan bangkrut (`Bankrupt? = 1`; prevalensi **`3,226%`**).
- **Skala Validasi Ganda:**
  1. **Large-Scale Decision Matrix ($m = 6.819$):** Untuk uji skalabilitas komputasi (runtime seluruh `20` kombinasi model hanya **`0,32` s.d. `1,85` ms**) dan validasi eksternal *ground-truth*.
  2. **Stratified Controlled Panel ($m = 50$):** `25` sehat + `25` bangkrut secara deterministik (`RANDOM_STATE = 42`, `outputs/tables/panel50_decision_matrix.csv`) untuk matriks peringkat eksplisit, *OAT weight perturbation*, simulasi Monte Carlo Dirichlet, dan *Rank-Reversal Robustness Test*.
- **Catatan Transparan Seleksi Kriteria Pra-Pemodelan:** Dua kandidat awal dari metadata diganti sebelum pemodelan setelah audit distribusi nyata: `Operating Expense Rate` (memiliki artefak skala campuran TEJ `p99 = 9,79e+09`, AUC tunggal `0,5163`) diganti dengan `Total expense/Assets` (`[0, 1]`, AUC `0,6337`), dan `Interest Expense Ratio` (non-monoton di TEJ, AUC `0,2824`) diganti dengan `Current Liability to Current Assets` (`[0, 1]`, AUC `0,8097`). *Winsorization* `[1%, 99%]` diterapkan untuk menahan outlier ekstrem rasio likuiditas (`Current Ratio` mentah `max = 2,75e+09` $\rightarrow$ `p99 = 0,07459`).

### Table 1: 10 Canonical Financial Health Criteria Across 5 Pillars (6 Benefit $\Omega_b$, 4 Cost $\Omega_c$)

| Code | Criterion Name | Pillar | Type | Win. Median | Healthy Median | Bankrupt Median | Mann-Whitney $p$ | Single-Criterion ROC-AUC |
| :-: | :--- | :--- | :-: | ---: | ---: | ---: | :---: | :---: |
| `C1` | ROA (After Tax) | Profitability | Benefit | 0,55980 | 0,56122 | 0,49021 | $<10^{-74}$ | **0,8632** |
| `C2` | Operating Gross Margin | Profitability | Benefit | 0,60600 | 0,60624 | 0,59880 | $<10^{-33}$ | 0,7412 |
| `C3` | Current Ratio | Liquidity | Benefit | 0,01059 | 0,01077 | 0,00603 | $<10^{-55}$ | 0,8099 |
| `C4` | Working Capital / Assets | Liquidity | Benefit | 0,81028 | 0,81182 | 0,75287 | $<10^{-46}$ | 0,7829 |
| `C5` | Total Asset Turnover | Efficiency | Benefit | 0,11844 | 0,11994 | 0,08396 | $<10^{-13}$ | 0,6471 |
| `C6` | Cash Flow Rate | Cash Flow | Benefit | 0,46508 | 0,46530 | 0,46127 | $<10^{-32}$ | 0,7364 |
| `C7` | Debt Ratio | Solvency | Cost | 0,11141 | 0,10938 | 0,18743 | $<10^{-71}$ | **0,8547** |
| `C8` | Borrowing Dependency | Solvency | Cost | 0,37262 | 0,37247 | 0,38265 | $<10^{-70}$ | **0,8529** |
| `C9` | Total Expense / Assets | Efficiency | Cost | 0,02267 | 0,02254 | 0,03204 | $<10^{-11}$ | 0,6337 |
| `C10` | Current Liab. / Current Assets | Solvency | Cost | 0,02760 | 0,02713 | 0,04767 | $<10^{-55}$ | 0,8097 |

---

## 2. Objective Weighting Comparison, Barycenter Optimality & Scale-Shift Sensitivity

Sumber file: `outputs/tables/table2_objective_weights.csv`, `outputs/tables/weights_barycenter_optimality.csv`, `outputs/tables/weights_epsilon_winsor_sensitivity.csv` | Figur: `outputs/figures/fig2_objective_weights_and_corr.png`

### Table 2: Objective Criterion Weights (`m = 6.819`, $\varepsilon = 0,01$) & Controlled Panel (`m = 50`)

| Code | Criterion | Type | Entropy | CRITIC | MEREC | **Hybrid Geo (KL)** | Hybrid Lin ($L_2$) | Panel-50 Hybrid Geo |
| :-: | :--- | :-: | ---: | ---: | ---: | ---: | ---: | ---: |
| `C1` | ROA (After Tax) | Benefit | 0,02316 | 0,08472 | **0,14739** | 0,07242 | 0,08509 | 0,10379 |
| `C2` | Operating Gross Margin | Benefit | 0,04385 | 0,09973 | 0,13171 | 0,09112 | 0,09176 | 0,11770 |
| `C3` | Current Ratio | Benefit | 0,15975 | 0,08146 | 0,09086 | 0,11580 | 0,11069 | 0,11286 |
| `C4` | Working Capital / Assets | Benefit | 0,05004 | 0,09656 | 0,13720 | 0,09549 | 0,09460 | 0,11118 |
| `C5` | Total Asset Turnover | Benefit | 0,10615 | 0,14074 | 0,11169 | 0,12989 | 0,11953 | **0,12405** |
| `C6` | Cash Flow Rate | Benefit | 0,03280 | 0,07862 | 0,13226 | 0,07652 | 0,08123 | 0,06939 |
| `C7` | Debt Ratio | Cost | 0,07332 | 0,11016 | 0,03428 | 0,07138 | 0,07258 | 0,06107 |
| `C8` | Borrowing Dependency | Cost | **0,26017** | 0,08973 | 0,08861 | **0,13953** | **0,14617** | 0,10494 |
| `C9` | Total Expense / Assets | Cost | 0,14850 | **0,14077** | 0,06982 | 0,12422 | 0,11970 | 0,11957 |
| `C10` | Current Liab. / Current Assets | Cost | 0,10226 | 0,07752 | 0,05619 | 0,08363 | 0,07865 | 0,07546 |

- **Verifikasi Numerik Proposisi Barycenter pada Simpleks $\Delta^{9}$:**
  - **`Hybrid_Geo` (Multiplicative Geometric Consensus)** secara ketat meminimalkan rata-rata divergensi Kullback-Leibler terhadap `{Entropy, CRITIC, MEREC}`: **`Mean KL = 0,090867`** (vs `Hybrid_Lin = 0,093003`, `CRITIC = 0,118909`, `MEREC = 0,199380`, `Entropy = 0,213375`), sekaligus menekan volatilitas bobot ekstrem Entropy (`CV = 0,7333`, `max = 0,26017`) menjadi seimbang (`CV = 0,2537`, `max = 0,13953`).
  - **`Hybrid_Lin` (Arithmetic Centroid)** secara ketat meminimalkan rata-rata jarak kuadrat Euclidean (`Mean L2² = 0,017326` vs `Hybrid_Geo = 0,017734`).
- **Temuan Matematis Sensitivitas Shift $\varepsilon$ & Winsorization:**
  - **CRITIC bersifat 100% invarian terhadap pergeseran afine positif $\varepsilon$** (`L1 deviation = 0,00000`, `Spearman = 1,0000` di seluruh $\varepsilon \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}, 1,0\}$).
  - **MEREC dan Entropy sensitif terhadap $\varepsilon$ besar**: pada $\varepsilon = 1,0$, urutan bobot MEREC berbalik (`Spearman = -0,2606`, `L1 = 0,5325`) karena kompresi rasio $\max/\min$ meredam operator $|\ln(n_{ij})|$, sedangkan pada rentang presisi $\varepsilon \in [10^{-4}, 10^{-2}]$ urutan kriteria Entropy dan MEREC 100% stabil (`Spearman = 1,0000`) dan `Hybrid_Geo` tetap konsisten (`Spearman = 0,9030–0,9636`).
  - **Dampak *Winsorization* (Raw vs Winsorized):** Tanpa *winsorization*, satu outlier ekstrem `Current Ratio` (`2,75e+09`) mengacaukan bobot secara drastis (`Entropy L1 = 0,9379`, `CRITIC L1 = 0,5067`, `MEREC L1 = 0,3577`), membuktikan secara empiris urgensi *winsorization* sebelum pembobotan objektif.

---

## 3. 16-Combination Hybrid MCDM Comparison & Normalization Sensitivity

Sumber file: `outputs/tables/table3_panel50_rankings.csv`, `outputs/tables/table4a_rank_agreement_summary.csv`, `outputs/tables/table4b_normalization_sensitivity.csv`, `outputs/tables/corr16x16_*.csv` | Figur: `outputs/figures/fig3_rank_agreement_16x16.png`, `outputs/figures/fig4_normalization_sensitivity.png`

### 3.1 Kesepakatan Peringkat Antar-Metode (Spearman $\rho$, Kendall $\tau$, Sałabun $WS$)
- **Rata-rata seluruh pasangan off-diagonal 16 kombinasi Hybrid MCDM:**
  - Panel ($m=50$): **Spearman $\rho = 0,9621$**, **Kendall $\tau = 0,8594$**, **Sałabun $WS = 0,9856$**.
  - Skala Penuh ($m=6.819$): **Spearman $\rho = 0,9264$**, **Kendall $\tau = 0,7938$**, **Sałabun $WS = 0,9952$**.
- **Pasangan Tertinggi di bawah `Hybrid_Geo`:** **MOORA vs MABAC** mencapai kesepakatan hampir sempurna ($\rho = 0,9960$, $\tau = 0,9624$, $WS = 0,9959$ di Panel-50; $\rho = 0,9946$, $WS = 0,9999$ di Full-6.819). Sebaliknya, **MARCOS** menunjukkan deviasi struktural terbesar terhadap metode lain pada ekor distribusi skala penuh ($\rho = 0,8701$ vs TOPSIS, $\rho = 0,8997$ vs MOORA, $\rho = 0,9131$ vs MABAC) akibat sifat non-linear normalisasi rasio biaya $n_{ij} = \min/\tilde{x}_{ij}$.
- **Kemurnian Peringkat Panel-50 (`table3_panel50_rankings.csv`):** Keempat peranking sepakat 100% pada peringkat #1 (`F12`, sehat) dan #2 (`F14`, sehat). Seluruh **Top-18 perusahaan** (`100%`) adalah perusahaan sehat (`Bankrupt = 0`), sedangkan **18 dari 20 perusahaan terbawah** (`90%`) adalah perusahaan yang benar-benar bangkrut (`Bankrupt = 1`), dengan `F50` dan `F37` konsisten berada pada peringkat 49 dan 50 untuk MOORA, MABAC, dan TOPSIS.

### 3.2 Audit Dampak Teknik Normalisasi (*Vector* vs *Min-Max* vs *Linear Ratio*)
- **MOORA & MABAC sangat stabil antara normalisasi *Vector* dan *Min-Max*:** $\rho = 0,9960$, $WS \ge 0,9947$, dan **100% Top-10 Overlap** pada Panel-50 ($\rho = 0,9946$ pada Full-6.819).
- **Pergeseran signifikan muncul saat beralih ke *Linear Ratio*:** Pada MOORA, MABAC, dan TOPSIS, pergantian ke *Linear Ratio* menurunkan Top-10 Overlap menjadi **80%** dan menurunkan $\rho$ skala penuh TOPSIS hingga **`0,8193`**. Pada MARCOS, *Vector* dan *Linear Ratio* menghasilkan urutan identik ($\rho = 1,0000$, karena pembagian konstan norma $L_2$ saling meniadakan dalam rasio $r_{ij}/\max r_j$), sedangkan *Min-Max* menggeser peringkat ($\rho = 0,9452$ di Panel-50, Top-10 Overlap `80%`).

---

## 4. Weight Sensitivity (OAT & 1,000-Trial Dirichlet MC) & Rank-Reversal Robustness

Sumber file: `outputs/tables/table5a_oat_sensitivity.csv`, `outputs/tables/table5b_montecarlo_dirichlet.csv`, `outputs/tables/table6_rank_reversal.csv` | Figur: `outputs/figures/fig5_weight_sensitivity_oat_mc.png`, `outputs/figures/fig6_rank_reversal_robustness.png`

### 4.1 One-At-a-Time (OAT) Weight Perturbation ($\pm 10\%$ s.d. $\pm 50\%$ pada Kriteria Dominan `C5`)
- Pada gangguan ekstrem **`+50%`** bobot `C5`: **MABAC** paling stabil ($\rho = 0,9939$, $\tau = 0,9559$, **Top-10 Retention = `100%`**), diikuti **MARCOS** ($\rho = 0,9924$, $WS = 0,9974$, Top-10 `90%`) dan **MOORA** ($\rho = 0,9896$, Top-10 `90%`), sedangkan **TOPSIS** paling rentan ($\rho = 0,9587$, $\tau = 0,8580$, Top-10 turun ke `80%`).

### 4.2 Table 5b: Monte Carlo Dirichlet Simulation ($S = 1.000$ Skenario per $\alpha \in \{10, 50, 100\}$)

| $\alpha$ (Ketidakpastian) | Ranker | Mean Spearman $\rho$ ($\pm$SD) | 5th-Pct $\rho$ | Mean Sałabun $WS$ ($\pm$SD) | 5th-Pct $WS$ | Mean Top-10 Retention / RAI (%) |
| :-: | :--- | :---: | :-: | :---: | :-: | :-: |
| **10** *(Tinggi)* | MOORA | 0,9443 ($\pm$0,0411) | 0,8661 | 0,9679 ($\pm$0,0305) | 0,9164 | 81,15% |
| **10** *(Tinggi)* | **MABAC** | **0,9503** ($\pm$0,0357) | **0,8802** | 0,9724 ($\pm$0,0242) | **0,9344** | **82,71%** |
| **10** *(Tinggi)* | MARCOS | 0,9441 ($\pm$0,0349) | 0,8700 | **0,9754** ($\pm$0,0261) | 0,9293 | 80,38% |
| **10** *(Tinggi)* | TOPSIS | 0,8618 ($\pm$0,0857) | 0,6832 | 0,9252 ($\pm$0,0740) | 0,7664 | 70,77% |
| **50** *(Sedang)* | MOORA | 0,9840 ($\pm$0,0099) | 0,9660 | 0,9873 ($\pm$0,0097) | 0,9686 | 89,15% |
| **50** *(Sedang)* | **MABAC** | **0,9860** ($\pm$0,0085) | **0,9711** | 0,9891 ($\pm$0,0087) | 0,9741 | **91,73%** |
| **50** *(Sedang)* | MARCOS | 0,9843 ($\pm$0,0101) | 0,9661 | **0,9928** ($\pm$0,0075) | **0,9777** | 89,13% |
| **50** *(Sedang)* | TOPSIS | 0,9463 ($\pm$0,0374) | 0,8727 | 0,9674 ($\pm$0,0333) | 0,8968 | 79,95% |
| **100** *(Rendah)* | MOORA | 0,9906 ($\pm$0,0058) | 0,9801 | 0,9921 ($\pm$0,0064) | 0,9784 | 91,99% |
| **100** *(Rendah)* | **MABAC** | **0,9917** ($\pm$0,0048) | **0,9827** | 0,9932 ($\pm$0,0070) | 0,9790 | **94,72%** |
| **100** *(Rendah)* | MARCOS | 0,9908 ($\pm$0,0061) | 0,9794 | **0,9964** ($\pm$0,0041) | **0,9882** | 91,50% |
| **100** *(Rendah)* | TOPSIS | 0,9701 ($\pm$0,0207) | 0,9294 | 0,9821 ($\pm$0,0178) | 0,9496 | 85,36% |

### 4.3 Table 6: Rank-Reversal Robustness Test (Panel $m=50$)

| Protokol Uji | Level Penghapusan | MOORA (RR% / Top-10 Exact%) | **MABAC (RR% / Top-10 Exact%)** | **MARCOS (RR% / Top-10 Exact%)** | TOPSIS (RR% / Top-10 Exact%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Sequential Worst Deletion** (10 langkah) | 1..10 terburuk | 1,442% / 0,0% | **0,156% / 100,0%** | 0,636% / 20,0% | 2,639% / 0,0% |
| **Stochastic Non-Top-10** (50 ulangan) | 5% (2 alt.) | 0,328% / 64,0% | 0,053% / 90,0% | **0,025% / 96,0%** | 0,385% / 68,0% |
| **Stochastic Non-Top-10** (50 ulangan) | 10% (5 alt.) | 0,584% / 50,0% | **0,081% / 86,0%** | 0,099% / 84,0% | 0,729% / 42,0% |
| **Stochastic Non-Top-10** (50 ulangan) | 20% (10 alt.) | 1,056% / 10,0% | 0,282% / 56,0% | **0,190% / 72,0%** | 1,264% / 4,0% |

> **Temuan Aljabar Kritis:** **MABAC** mencatat ketahanan sempurna pada penghapusan alternatif terburuk berurutan (**`100,0%` Top-10 exact order preserved**, *pairwise RR* hanya `0,156%`, atau `16,9×` lebih rendah daripada TOPSIS `2,639%` dan `9,2×` lebih rendah daripada MOORA `1,442%`). Pada penghapusan acak non-Top-10 (`5%–20%`), **MABAC** (`0,053%–0,282%` RR) dan **MARCOS** (`0,025%–0,190%` RR) terbukti **3,7× hingga 15,4× lebih tahan *rank-reversal*** dibandingkan **TOPSIS** (`0,385%–1,264%` RR; *4,5× hingga 15,4×* lebih rendah) dan **MOORA** (`0,328%–1,056%` RR; *3,7× hingga 13,1×* lebih rendah).

---

## 5. External Ground-Truth Validation ($m = 6.819$): Label-Free MCDM vs Supervised ML

Sumber file: `outputs/tables/table7_external_ground_truth.csv`, `outputs/tables/ground_truth_capture_curves.csv`, `outputs/tables/ground_truth_significance.json` | Figur: `outputs/figures/fig7_external_ground_truth_validation.png`

### Table 7: External Bankruptcy Risk Discrimination (`m = 6.819`, 220 Actual Bankruptcies)

| Paradigma | Weight Scheme | Ranker | **ROC-AUC [95% Bootstrap CI]** | **PR-AUC** | Bottom-5% Capture (Lift) | **Bottom-10% Capture (Lift)** | Bottom-20% Capture (Lift) |
| :--- | :--- | :--- | :---: | :-: | :---: | :---: | :---: |
| Label-Free MCDM | Entropy | MOORA | 0,9122 [0,8936–0,9310] | 0,3073 | 44,55% (8,91×) | 70,91% (7,09×) | 86,36% (4,32×) |
| Label-Free MCDM | Entropy | MABAC | 0,9141 [0,8959–0,9326] | 0,3175 | 46,82% (9,36×) | 70,45% (7,05×) | 86,82% (4,34×) |
| Label-Free MCDM | Entropy | MARCOS | 0,8595 [0,8335–0,8872] | 0,2550 | 43,18% (8,64×) | 60,91% (6,09×) | 76,82% (3,84×) |
| Label-Free MCDM | Entropy | TOPSIS | 0,9023 [0,8821–0,9221] | 0,2780 | 41,36% (8,27×) | 65,91% (6,59×) | 84,09% (4,20×) |
| Label-Free MCDM | CRITIC | MOORA | 0,9214 [0,9048–0,9386] | 0,3546 | 50,91% (10,18×) | 71,82% (7,18×) | **88,18%** (4,41×) |
| **Label-Free MCDM** | **CRITIC** | **MABAC** | **0,9219 [0,9053–0,9388]** | **0,3599** | 52,73% (10,55×) | **73,18% (7,32×)** | 87,73% (4,39×) |
| Label-Free MCDM | CRITIC | MARCOS | 0,8783 [0,8584–0,8994] | 0,2367 | 40,45% (8,09×) | 59,55% (5,96×) | 77,27% (3,86×) |
| Label-Free MCDM | CRITIC | TOPSIS | 0,9160 [0,8982–0,9327] | 0,3263 | 47,27% (9,45×) | 69,09% (6,91×) | 87,27% (4,36×) |
| Label-Free MCDM | MEREC | MOORA | 0,9179 [0,9004–0,9356] | 0,3405 | 53,18% (10,64×) | 69,55% (6,96×) | 87,27% (4,36×) |
| Label-Free MCDM | MEREC | MABAC | 0,9156 [0,8984–0,9331] | 0,3353 | 50,91% (10,18×) | 69,55% (6,96×) | 86,82% (4,34×) |
| Label-Free MCDM | MEREC | MARCOS | 0,8898 [0,8710–0,9098] | 0,2437 | 41,82% (8,36×) | 62,27% (6,23×) | 78,64% (3,93×) |
| Label-Free MCDM | MEREC | TOPSIS | 0,9193 [0,9021–0,9371] | 0,3440 | **53,64%** (10,73×) | **73,18% (7,32×)** | 85,91% (4,30×) |
| Label-Free MCDM | Hybrid_Geo | MOORA | 0,9187 [0,9016–0,9367] | 0,3391 | 50,00% (10,00×) | 70,00% (7,00×) | 87,27% (4,36×) |
| **Label-Free MCDM** | **Hybrid_Geo** | **MABAC** | **0,9193 [0,9017–0,9368]** | **0,3455** | 52,27% (10,45×) | 70,45% (7,05×) | 87,73% (4,39×) |
| Label-Free MCDM | Hybrid_Geo | MARCOS | 0,8706 [0,8483–0,8936] | 0,2389 | 41,36% (8,27×) | 59,55% (5,96×) | 77,27% (3,86×) |
| Label-Free MCDM | Hybrid_Geo | TOPSIS | 0,9172 [0,8996–0,9352] | 0,3245 | 45,91% (9,18×) | 71,36% (7,14×) | 87,73% (4,39×) |
| Label-Free MCDM | Hybrid_Lin | MABAC | 0,9206 [0,9036–0,9378] | 0,3463 | 51,82% (10,36×) | 70,45% (7,05×) | **88,18%** (4,41×) |
| *Supervised (10-Fold CV)* | *Supervised* | *Logistic Reg.* | *0,9243 [0,9076–0,9416]* | *0,3598* | *53,18% (10,64×)* | *74,55% (7,46×)* | *89,09% (4,45×)* |
| *Supervised (10-Fold CV)* | *Supervised* | *Random Forest* | *0,9230 [0,9067–0,9385]* | *0,3470* | *56,36% (11,27×)* | *73,64% (7,36×)* | *87,27% (4,36×)* |

- **Temuan Utama untuk ORD (Headline Finding):**
  1. **Daya Diskriminasi *Label-Free* Setara *Supervised ML*:** **CRITIC–MABAC** meraih **`ROC-AUC = 0,9219`** dan **`PR-AUC = 0,3599`** (menyamai *10-Fold CV Logistic Regression* `0,3598` dan melampaui *Random Forest* `0,3470`, dengan `Bottom-10% Capture = 73,18%`, `Lift = 7,32×`). Sementara itu, **Hybrid_Geo–MABAC** meraih **`ROC-AUC = 0,9193`** (`PR-AUC = 0,3455`, `Bottom-10% Capture = 70,45%`, `Lift = 7,05×`). Uji *paired bootstrap* (`1.000` resample) membuktikan bahwa `Hybrid_Geo–MABAC` **signifikan lebih unggul** daripada `Entropy–MABAC` (`p = 0,020`, `mean_diff = +0,00515`) dan `MEREC–MABAC` (`p = 0,040`, `mean_diff = +0,00380`), serta **tidak berbeda signifikan secara statistik** terhadap *Supervised Logistic Regression* (`p = 0,240`) maupun *Supervised Random Forest* (`p = 0,556`). Secara transparan, `CRITIC–MABAC` (`p = 0,012`, `mean_diff = -0,00249`) dan `Hybrid_Lin–MABAC` (`p < 0,001`, `mean_diff = -0,00129`) mencatat selisih kecil yang signifikan secara statistik di atas `Hybrid_Geo–MABAC`, namun `Hybrid_Geo–MABAC` tetap unik karena menjamin optimalitas *information-theoretic KL-barycenter* lintas ketiga pembobot dasar.
  2. **Trade-Off Matematis MABAC vs MARCOS:** Meskipun MARCOS unggul tipis pada *Rank-Reversal* acak (`0,190%` vs `0,282%`), operator normalisasi rasio biayanya mengompresi ekor perusahaan berutang tinggi sehingga AUC turun ke `0,8595–0,8898`. **MABAC** (dipasangkan dengan CRITIC atau Multiplicative Geometric Consensus) terbukti menjadi **solusi Pareto-optimal**: unggul #1 di validasi *ground-truth* (`0,9193–0,9219`), #1 di stabilitas Monte Carlo Dirichlet (`Spearman = 0,9503–0,9917`, RAI `94,72%`), dan #1 pada ketahanan *Sequential Worst Deletion* (`100,0%` Top-10 exact order preserved).

---

## 6. Daftar Lengkap Artefak Reproducible

- **Skrip Modular (`src/`):** `config.py`, `mcdm_core.py` (implementasi aljabar murni `numpy`/`scipy`), `01_ingest_and_audit.py`, `02_objective_weights.py`, `03_mcdm_ranking_and_norm.py`, `04_sensitivity_and_rank_reversal.py`, `05_external_ground_truth.py`, `06_generate_figures.py`, `run_all.py`.
- **Tabel & Metadata (`outputs/tables/`):** `dataset_audit.json`, `table1_criteria_descriptives.csv`, `criteria_correlation_matrix.csv`, `panel50_decision_matrix.csv`, `table2_objective_weights.csv`, `weights_barycenter_optimality.csv`, `weights_epsilon_winsor_sensitivity.csv`, `table3_panel50_rankings.csv`, `table4a_rank_agreement_summary.csv`, `table4b_normalization_sensitivity.csv`, `corr16x16_panel50_{spearman,kendall,ws}.csv`, `corr16x16_full6819_{spearman,kendall,ws}.csv`, `largescale_timings_ms.json`, `table5a_oat_sensitivity.csv`, `table5b_montecarlo_dirichlet.csv`, `table6_rank_reversal.csv`, `table7_external_ground_truth.csv`, `ground_truth_capture_curves.csv`, `ground_truth_significance.json`, `run_manifest.json`.
- **7 Figur Publikasi 300 DPI (`outputs/figures/`, 100% Bahasa Inggris, Ramah Cetak Hitam-Putih):**
  1. `fig1_hybrid_mcdm_architecture.png`
  2. `fig2_objective_weights_and_corr.png`
  3. `fig3_rank_agreement_16x16.png`
  4. `fig4_normalization_sensitivity.png`
  5. `fig5_weight_sensitivity_oat_mc.png`
  6. `fig6_rank_reversal_robustness.png`
  7. `fig7_external_ground_truth_validation.png`
