# Kurasi Dataset Publik & Desain Eksperimen Matematis Hybrid MCDM (Target: Operations Research and Decisions / ORD)

- **Penulis:**
  - **Adi Muhamad Muhsidi*** (Corresponding Author, ORCID: `0009-0000-7024-9942`, `adi.muhamad@uniku.ac.id`), *Department of Digital Business, Faculty of Economics and Business, Universitas Kuningan, Indonesia*
  - **Fahmi Yusuf** (ORCID: `0000-0002-6535-9650`, `fahmionline@uniku.ac.id`), *Department of Information Systems, Faculty of Computer Science, Universitas Kuningan, Indonesia*
  - **Satria Abadi** (ORCID: `0000-0001-7355-9428`, `satriaabadi@meta.upsi.edu.my`), *Faculty of Computing and Meta-Technology, Universiti Pendidikan Sultan Idris, Malaysia*
- **Target Jurnal:** *Operations Research and Decisions* (ORD), Wrocław University of Science and Technology (`https://www.ord.pwr.edu.pl`), Diamond Open Access (Scopus Q3)
- **Topik Penelitian:** Hybrid Multi-Criteria Decision Making berbasis pembobotan objektif (*Shannon Entropy*, *Criteria Importance Through Intercriteria Correlation* / CRITIC, *Method based on the Removal Effects of Criteria* / MEREC, dan *Multiplicative Geometric Consensus* / `Hybrid_Geo`) $\times$ pemeringkatan kompromi multikriteria (MOORA, MABAC, MARCOS, TOPSIS) + analisis sensitivitas normalisasi & bobot, uji ketahanan *rank-reversal*, dan validasi eksternal tanpa label (*label-free*) pada keputusan strategis Bisnis Digital
- **Status Dokumen:** Tereksekusi & Terverifikasi (hasil empiris lengkap tercatat pada `experiment_results_ord.md` dan `outputs/tables/`)
- **Prinsip Integritas:** Seluruh URL, status HTTP, DOI, lisensi, jumlah observasi, dan daftar nama variabel pada dokumen ini diverifikasi langsung dari API/metadata sumber resmi tanpa fabrikasi angka.

---

## 1. Kurasi 3 Opsi Dataset Publik Bereputasi (Seluruhnya Terverifikasi HTTP 200 Tanpa Login)

Ketiga opsi dataset berikut dievaluasi agar: (1) legal dan terbuka dengan lisensi **CC BY 4.0** serta DOI resmi, (2) dapat diunduh langsung secara programatik (**HTTP 200** tanpa login/token Kaggle), dan (3) mewakili 3 domain strategis Bisnis Digital yang berbeda untuk dibandingkan secara objektif.

### 1.1 Tabel Komparasi 3 Opsi Dataset Publik

| Aspek Evaluasi | Opsi 1: UCI Taiwanese Bankruptcy Prediction (ID 572) *(Terpilih)* | Opsi 2: DataCo Smart Supply Chain (Mendeley Data v5) | Opsi 3: UCI Statlog German Credit Data (ID 144) *(+ Sub-Varian ID 350)* |
| :--- | :--- | :--- | :--- |
| **Domain Bisnis Digital** | *Digital Fintech & B2B Corporate Creditworthiness / Financial Health Ranking* | *Digital E-Commerce Supply Chain & Product Category / Fulfillment Ranking* | *Digital Micro-Credit & MSME Financing Eligibility Ranking* |
| **Sumber Resmi & URL** | UCI ML Repository: [archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction](https://archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction) | Mendeley Data v5: [data.mendeley.com/datasets/8gx2fvg2k6/5](https://data.mendeley.com/datasets/8gx2fvg2k6/5) | UCI ML Repository: [archive.ics.uci.edu/dataset/144/statlog+german+credit+data](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) |
| **Direct Download & Status HTTP** | `https://archive.ics.uci.edu/static/public/572/data.csv` (**HTTP 200** terverifikasi) | `https://data.mendeley.com/public-files/datasets/8gx2fvg2k6/files/72784be5-36d3-44fe-b75d-0edbf1999f65/file_downloaded` (**HTTP 200**, `95.910.149` bytes) | `https://archive.ics.uci.edu/static/public/144/data.csv` (**HTTP 200** terverifikasi) |
| **DOI & Sitasi Asli** | DOI Dataset: `10.24432/C5004D`; Paper asli: Liang et al. (2016), *European Journal of Operational Research*, 252(2), 561–572, DOI: `10.1016/j.ejor.2016.01.012` | DOI Dataset: `10.17632/8gx2fvg2k6.5` (Constante, Silva, & Pereira, 2019, Mendeley Data) | DOI Dataset: `10.24432/C5NC77` (Hofmann, 1994); *[Sub-varian ID 350: DOI `10.24432/C55S3H`, Yeh & Lien (2009), ESWA `10.1016/j.eswa.2007.12.020`]* |
| **Lisensi** | **CC BY 4.0** | **CC BY 4.0** | **CC BY 4.0** |
| **Skala Data & Missing Values** | **6.819** perusahaan, **95** fitur (**88 kontinu + 7 integer**), **0 missing values** | **180.519** transaksi, **53** kolom (~95,9 MB) $\rightarrow$ diagregasi ke ~50 kategori produk / ~118 produk | **1.000** pemohon kredit, **20** atribut (**7 integer, 11 kategorikal, 2 biner**), **0 missing values** |
| **Struktur Kriteria Benefit vs Cost** | **Sangat Ideal (100% Rasio Kontinu):** 10 rasio finansial murni lintas 5 pilar (Profitabilitas, Likuiditas, Solvabilitas/Leverage, Efisiensi, Arus Kas) tanpa encoding kategorikal | **Sangat Baik (Agregat E-Commerce):** 8 kriteria Benefit (Sales, Profit/Order, On-Time Rate, Volume) & Cost (Shipping Days, Late Risk, Discount Rate, Fraud/Cancel Rate) | **Terbatas secara Aljabar:** Hanya 7 atribut numerik asli; 11 atribut kategorikal perlu konversi ordinal yang rawan kritik *scaling sensitivity* |
| **Validasi Eksternal (*Ground-Truth*)** | **Sangat Kuat (Biner Eksplisit):** Status aktual `Bankrupt?` $\in \{0,1\}$ $\rightarrow$ evaluasi **ROC-AUC, PR-AUC, Bottom-K% Distress Capture & Lift** tanpa pelatihan *supervised* | **Menengah (Temporal Out-of-Time):** Validasi peringkat periode awal terhadap *realized profit* & *on-time fulfillment* periode berikutnya | **Kuat (Biner Eksplisit):** Status aktual `Good` vs `Bad` credit risk (700/300) $\rightarrow$ ROC-AUC, Precision@K, Lift |
| **Kesesuaian Riset Operasi & ORD** | **Tertinggi (10/10):** ruang fitur $\mathbb{R}$ kontinu murni, struktur multikolinearitas kaya untuk uji CRITIC vs Entropy vs MEREC, plus validasi *large-scale MCDM* dan *ground-truth* | **Tinggi (8,5/10):** sangat kuat pada konteks e-commerce dan rantai pasok, namun berkas besar (~96 MB) dan butuh pra-agregasi yang mereduksi observasi mentah | **Sedang (7/10):** ringan dan populer, namun dominasi atribut kategorikal melemahkan analisis aljabar normalisasi/CRITIC/MEREC |

---

### 1.2 Detail Verifikasi Tiap Opsi Dataset

#### Opsi 1: UCI Taiwanese Bankruptcy Prediction (Dataset ID 572) *(Terpilih)*
- **Provenance & Akses:** Berasal dari *Taiwan Economic Journal* (1999–2009), dipublikasikan pada *European Journal of Operational Research* (Liang, Lu, Tsai, & Shih, 2016, `10.1016/j.ejor.2016.01.012`), DOI UCI `10.24432/C5004D`, lisensi CC BY 4.0, direct CSV `https://archive.ics.uci.edu/static/public/572/data.csv` (HTTP 200).
- **10 Kriteria Kanonis Terpilih dan Terverifikasi (5 Pilar Keuangan Korporasi/Fintech):**
  - **Kriteria *Benefit* ($\Omega_b$, 6 kriteria; semakin tinggi semakin sehat):**
    1. `ROA(A) before interest and % after tax` (Profitabilitas aset)
    2. `Operating Gross Margin` (Margin laba kotor operasional)
    3. `Current Ratio` (Likuiditas jangka pendek)
    4. `Working Capital to Total Assets` (Kecukupan modal kerja terhadap total aset)
    5. `Total Asset Turnover` (Efisiensi perputaran aset)
    6. `Cash flow rate` (Kekuatan arus kas operasional)
  - **Kriteria *Cost* ($\Omega_c$, 4 kriteria; semakin rendah semakin sehat):**
    7. `Debt ratio %` (Beban utang terhadap aset)
    8. `Borrowing dependency` (Ketergantungan pinjaman eksternal)
    9. `Total expense/Assets` (Rasio total beban terhadap aset; menggantikan kandidat awal `Operating Expense Rate` yang mengandung artefak skala campuran TEJ)
    10. `Current Liability to Current Assets` (Beban kewajiban lancar terhadap aset lancar; menggantikan kandidat awal `Interest Expense Ratio` yang bersifat non-monoton pada data TEJ)
  - *(Catatan audit: uji sensitivitas terhadap kedua kandidat awal tetap terdokumentasi di `qa/original_criteria_robustness.py` dan `qa/original_criteria_robustness.csv`.)*
  - **Target Validasi Eksternal (tidak masuk matriks MCDM):** `Bankrupt?` ($\in \{0,1\}$).
- **Kelebihan Utama untuk Desain Eksperimen:**
  1. Seluruh kriteria bertipe kontinu rasio murni (**0 nilai hilang**, **0 encoding arbitrer**), ideal untuk pembuktian matematis sifat normalisasi, dispersi Entropy, matriks korelasi CRITIC, dan efek penghapusan logaritmik MEREC.
  2. Mendukung **validasi dua skala**: *Large-Scale MCDM* pada seluruh $m = 6.819$ perusahaan (membuktikan skalabilitas komputasi & validasi *ground-truth* `ROC-AUC` / `PR-AUC` / `Bottom-10% Bankruptcy Capture`) sekaligus **Panel Terkontrol ($m = 50$ perusahaan terstratifikasi: 25 sehat + 25 bangkrut)** untuk tabel peringkat eksplisit dan uji *Rank-Reversal* sistematis.
  3. Relevan langsung dengan Bisnis Digital (penilaian kelayakan mitra/korporasi pada platform *B2B digital lending*, *supply-chain finance*, dan *fintech risk scoring* tanpa ketergantungan pelatihan *black-box ML*).
- **Keterbatasan & Mitigasi:** Terdapat outlier/skewness ekstrem pada rasio keuangan (mis. `Current Ratio` mentah `max = 2,75e+09`), dimitigasi dengan *quantile winsorization* terkontrol ($[1\%, 99\%]$) serta uji sensitivitas tanpa *winsorization*, dan pemilihan kriteria bebas duplikasi sempurna agar uji korelasi CRITIC realistis.

#### Opsi 2: DataCo Smart Supply Chain for Big Data Analysis (Mendeley Data v5)
- **Provenance & Akses:** Mendeley Data v5, DOI `10.17632/8gx2fvg2k6.5`, CC BY 4.0, direct CSV `DataCoSupplyChainDataset.csv` (`95,91 MB`, HTTP 200) dan kamus data `DescriptionDataCoSupplyChain.csv` (`3,44 KB`, HTTP 200, 53 variabel terverifikasi).
- **Formulasi Matriks MCDM:** Agregasi 180.519 pesanan ke level **Kategori Produk E-Commerce** (`Category Name`) atau **Unit Pasar × Departemen** (`Market` × `Department Name`):
  - **Benefit ($\Omega_b$):** Total `Sales`, rata-rata `Order Profit Per Order`, rata-rata `Order Item Profit Ratio`, *On-Time Delivery Rate* (`1 - mean(Late_delivery_risk)`), volume order (`Order Id` unik).
  - **Cost ($\Omega_c$):** Rata-rata `Days for shipping (real)`, *Delivery Delay Gap* (`Days for shipping (real) - Days for shipment (scheduled)`), rata-rata `Order Item Discount Rate`, rasio status `CANCELED` + `SUSPECTED_FRAUD`.
- **Kelebihan:** Narasi e-commerce dan manajemen rantai pasok digital sangat kuat serta mendukung validasi temporal (*out-of-time realized profit & fulfillment*).
- **Keterbatasan:** Ukuran berkas mentah ~96 MB, entitas alternatif bersifat agregat buatan (bukan entitas individual dengan label *ground-truth* biner bawaan), dan sensitif terhadap filter kategori bervolume kecil.

#### Opsi 3: UCI Statlog (German Credit Data) (Dataset ID 144) *(+ Catatan Sub-Varian ID 350)*
- **Provenance & Akses:** UCI ID 144, DOI `10.24432/C5NC77`, CC BY 4.0, direct CSV HTTP 200 (`1.000` pemohon, 20 atribut, 0 missing values, 700 Good / 300 Bad).
- **Kelebihan:** Sangat ringan (<150 KB), akrab di domain kredit mikro/UMKM digital, dan memiliki *ground-truth* risiko kredit langsung.
- **Keterbatasan:** 11 dari 20 atribut bersifat kategorikal sehingga kurang murni untuk analisis aljabar di ORD. *(Sub-varian alternatif bila tetap memilih domain kredit konsumen: **UCI Default of Credit Card Clients ID 350**, DOI `10.24432/C55S3H`, CC BY 4.0, direct CSV HTTP 200, $N = 30.000$, 23 fitur seluruhnya integer/numerik, rujukan Yeh & Lien 2009 ESWA `10.1016/j.eswa.2007.12.020`.)*

### 1.3 Rekomendasi Terpilih untuk *Operations Research and Decisions* (ORD)
**Pilihan Terkunci: Opsi 1 (UCI Taiwanese Bankruptcy Prediction, ID 572, DOI `10.24432/C5004D`).**
Alasan penentu:
1. **Paling kuat untuk analisis metodologi di ORD** karena 100% kriteria rasio kontinu riil tanpa kompromi encoding kategorikal, memiliki struktur korelasi antar-kriteria nyata untuk membedah keunggulan aljabar Entropy vs CRITIC vs MEREC vs Hybrid Weights, dan langsung dapat diunduh HTTP 200 (~10,9 MB).
2. **Menghadirkan kontribusi validasi ganda (Internal Mathematical Stability + External Ground-Truth ROC-AUC/Lift)** pada skala besar ($m = 6.819$ perusahaan) sekaligus panel evaluasi terperinci ($m = 50$), yang melampaui studi komparatif MCDM konvensional.
3. **Kesesuaian penuh dengan Bisnis Digital dan Kolaborasi UNIKU–UPSI:** Penilaian kesehatan finansial korporasi/mitra bisnis untuk ekosistem *fintech*, *digital supply-chain finance*, dan *automated credit screening* sangat relevan dengan fokus riset Departemen Bisnis Digital, Sistem Informasi (UNIKU), dan Komputasi (UPSI Malaysia).

---

## 2. Desain Metodologi Matematis Hybrid MCDM

```mermaid
flowchart LR
    A["Decision Matrix X\n(m alternatives x n criteria)\nPartitioned: Benefit vs Cost"] --> B["Positive Domain Prep\n(Quantile Winsorization +\nStrict Positive Shift eps)"]
    B --> C["4 Objective Weighting Schemes\nW1: Shannon Entropy\nW2: CRITIC\nW3: MEREC\nW4: Hybrid Geometric & Linear"]
    C --> D["4 Ranking Methods (16 Hybrids)\nR1: MOORA (Vector)\nR2: MABAC (Min-Max)\nR3: MARCOS (Linear Ratio)\nR4: TOPSIS (Baseline)"]
    D --> E["Normalization Sensitivity\n(Vector vs Min-Max vs Ratio)"]
    D --> F["Mathematical Validation Suite\n1. Spearman, Kendall, Salabun WS\n2. OAT +-10..50% & 1,000 Dirichlet MC\n3. Rank-Reversal Robustness Test"]
    D --> G["External Ground-Truth Audit\n(ROC-AUC, PR-AUC, Bottom-K%\nDistress Capture & Lift)"]
```

### 2.1 Formulasi Matriks Keputusan & Transformasi Domain Positif Ketat
Diberikan matriks keputusan $X = [x_{ij}]_{m \times n}$ dengan $m$ alternatif dan $n$ kriteria yang dipartisi menjadi himpunan kriteria keuntungan $\Omega_b$ (*benefit*) dan biaya $\Omega_c$ (*cost*), di mana $\Omega_b \cup \Omega_c = \{1,\dots,n\}$ dan $\Omega_b \cap \Omega_c = \emptyset$.

Karena beberapa metode (*Shannon Entropy* dan *MEREC*) memerlukan entri bernilai positif ketat ($\tilde{x}_{ij} > 0$) agar $\ln(p_{ij})$ dan $\ln(n_{ij}^x)$ terdefinisi tanpa singularitas pada $0$ atau nilai negatif, diterapkan pra-transformasi terdefinisi baik:
1. *Winsorization* persentil $[q_{\text{low}}, q_{\text{high}}] = [1\%, 99\%]$ per kriteria (dengan uji sensitivitas terhadap data mentah tanpa *winsorization* untuk membuktikan ketangguhan terhadap outlier ekstrem).
2. Transformasi afine positif ketat:
   $$\tilde{x}_{ij} = \frac{x_{ij} - \min_k x_{kj}}{\max_k x_{kj} - \min_k x_{kj}} + \varepsilon, \quad \varepsilon = 0{,}01$$
   *(Dilengkapi uji stabilitas parameter $\varepsilon \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}, 1{,}0\}$ sebagai bukti kekokohan numerik).*

---

### 2.2 Empat Skema Pembobotan Objektif (3 Tunggal + 1 Hybrid Consensus)

Seluruh vektor bobot $\mathbf{w} = (w_1, \dots, w_n)^\top$ berada pada simpleks probabilitas $\Delta^{n-1} = \{\mathbf{w} \in \mathbb{R}_{>0}^n : \sum_{j=1}^n w_j = 1\}$.

1. **W1 (Shannon Entropy: Sensitivitas Dispersi Informasi):**
   $$p_{ij} = \frac{\tilde{x}_{ij}}{\sum_{i=1}^m \tilde{x}_{ij}}, \quad e_j = -\frac{1}{\ln m} \sum_{i=1}^m p_{ij} \ln(p_{ij}), \quad d_j = 1 - e_j, \quad w_j^{(E)} = \frac{d_j}{\sum_{k=1}^n d_k}$$

2. **W2 (CRITIC: *Criteria Importance Through Intercriteria Correlation*, Diakoulaki et al., 1995):**
   Menggunakan matriks ternormalisasi Min-Max searah (benefit: $\frac{x_{ij}-x_j^{\min}}{x_j^{\max}-x_j^{\min}}$, cost: $\frac{x_j^{\max}-x_{ij}}{x_j^{\max}-x_j^{\min}}$) dengan simpangan baku $\sigma_j$ dan koefisien korelasi Pearson $r_{jk}$ antar-kriteria:
   $$C_j = \sigma_j \sum_{k=1}^n (1 - r_{jk}), \quad w_j^{(C)} = \frac{C_j}{\sum_{l=1}^n C_l}$$
   *Karakteristik matematis:* Menghukum kriteria yang saling berkorelasi tinggi (redundan) sekaligus menghargai kontras variabilitas tinggi.

3. **W3 (MEREC: *Method based on the Removal Effects of Criteria*, Keshavarz-Ghorabaee et al., 2021):**
   Normalisasi searah biaya (bernilai pada $(0,1]$):
   $$n_{ij}^x = \begin{cases} \dfrac{\min_k \tilde{x}_{kj}}{\tilde{x}_{ij}}, & j \in \Omega_b \\[8pt] \dfrac{\tilde{x}_{ij}}{\max_k \tilde{x}_{kj}}, & j \in \Omega_c \end{cases}$$
   Kinerja keseluruhan alternatif $S_i$ dan kinerja setelah penghapusan kriteria ke-$j$ ($S'_{ij}$):
   $$S_i = \ln\!\left(1 + \frac{1}{n}\sum_{k=1}^n |\ln(n_{ik}^x)|\right), \quad S'_{ij} = \ln\!\left(1 + \frac{1}{n}\sum_{k \neq j} |\ln(n_{ik}^x)|\right)$$
   $$E_j = \sum_{i=1}^m |S'_{ij} - S_i|, \quad w_j^{(M)} = \frac{E_j}{\sum_{k=1}^n E_k}$$
   *Karakteristik matematis:* Berbasis efek kausal penghapusan kriteria terhadap fungsi utilitas non-linear logaritmik, bukan sekadar varians marjinal.

4. **W4 (Hybrid Combined Objective Weights: Kontribusi Matematis Inti):**
   Karena Entropy (dispersi), CRITIC (kontras-konflik korelasi), dan MEREC (efek penghapusan logaritmik) menangkap tiga sifat aljabar yang saling melengkapi, dirumuskan **Multiplicative Geometric Consensus (MGC)**:
   $$w_j^{(\text{Hyb-Geo})} = \frac{\left(w_j^{(E)} \cdot w_j^{(C)} \cdot w_j^{(M)}\right)^{1/3}}{\sum_{k=1}^n \left(w_k^{(E)} \cdot w_k^{(C)} \cdot w_k^{(M)}\right)^{1/3}}$$
   *Proposisi Matematis yang Dibuktikan & Diuji di Manuskrip:*
   - Pada simpleks $\Delta^{n-1}$, bobot **rata-rata aritmetik** $\mathbf{w}^{(\text{Hyb-Lin})} = \frac{1}{3}(\mathbf{w}^{(E)}+\mathbf{w}^{(C)}+\mathbf{w}^{(M)})$ adalah solusi unik minimisasi deviasi kuadratik Euclidean $\arg\min_{\mathbf{w} \in \Delta^{n-1}} \sum_{t} \|\mathbf{w}-\mathbf{w}^{(t)}\|_2^2$, sedangkan **konsensus geometrik** $\mathbf{w}^{(\text{Hyb-Geo})}$ meminimalkan rata-rata divergensi Kullback-Leibler (*information-theoretic barycenter*) $\arg\min_{\mathbf{w} \in \Delta^{n-1}} \frac{1}{3}\sum_t D_{\text{KL}}(\mathbf{w} \parallel \mathbf{w}^{(t)})$ dan mencegah satu metode ekstrem mendominasi bobot final. Keduanya dibandingkan secara empiris.

---

### 2.3 Empat Metode Perangkingan Multikriteria & Uji Dampak Normalisasi

Masing-masing dari 4 skema bobot dipasangkan dengan 4 metode perangkingan (**16 kombinasi Hybrid MCDM**):

1. **R1 (MOORA: *Ratio System*, Brauers & Zavadskas, 2009):**
   $$r_{ij}^{\text{vec}} = \frac{\tilde{x}_{ij}}{\sqrt{\sum_{i=1}^m \tilde{x}_{ij}^2}}, \quad y_i^{\text{MOORA}} = \sum_{j \in \Omega_b} w_j r_{ij}^{\text{vec}} - \sum_{j \in \Omega_c} w_j r_{ij}^{\text{vec}}$$
2. **R2 (MABAC: *Multi-Attributive Border Approximation Area Comparison*, Pamučar & Ćirović, 2015):**
   Normalisasi Min-Max searah $r_{ij}^{\text{mm}} \in [0,1]$, matriks tertimbang $v_{ij} = w_j(r_{ij}^{\text{mm}} + 1)$, vektor *Border Approximation Area* $g_j = \left(\prod_{i=1}^m v_{ij}\right)^{1/m}$, matriks jarak $q_{ij} = v_{ij} - g_j$, skor akhir $S_i^{\text{MABAC}} = \sum_{j=1}^n q_{ij}$.
3. **R3 (MARCOS: *Measurement of Alternatives and Ranking according to Compromise Solution*, Stević et al., 2020):**
   Matriks diperluas dengan solusi Anti-Ideal ($AAI_j$) dan Ideal ($AI_j$); normalisasi rasio linear $n_{ij} = \tilde{x}_{ij}/\tilde{x}_{ai,j}$ ($j \in \Omega_b$) atau $n_{ij} = \tilde{x}_{ai,j}/\tilde{x}_{ij}$ ($j \in \Omega_c$); agregasi $S_i = \sum_j w_j n_{ij}$; derajat utilitas $K_i^- = S_i/S_{aai}$ dan $K_i^+ = S_i/S_{ai}$; fungsi utilitas $f(K_i^-) = \frac{K_i^+}{K_i^+ + K_i^-}$, $f(K_i^+) = \frac{K_i^-}{K_i^+ + K_i^-}$; skor kompromi:
   $$f(K_i)^{\text{MARCOS}} = \frac{K_i^+ + K_i^-}{1 + \frac{1-f(K_i^+)}{f(K_i^+)} + \frac{1-f(K_i^-)}{f(K_i^-)}}$$
4. **R4 (TOPSIS: Baseline Klasik):**
   Normalisasi vektor $v_{ij} = w_j r_{ij}^{\text{vec}}$, jarak Euclidean ke solusi ideal positif ($D_i^+$) dan negatif ($D_i^-$), skor kedekatan relatif $CC_i^{\text{TOPSIS}} = \frac{D_i^-}{D_i^+ + D_i^-}$.

- **Audit Sensitivitas Teknik Normalisasi:** Pada skema bobot `Hybrid_Geo` ($\mathbf{w}^{(\text{Hyb-Geo})}$), dilakukan uji silang ketiga teknik normalisasi (**Vector**, **Min-Max**, **Linear Max-Min Ratio**) untuk mengukur sensitivitas peringkat spesifik terhadap operator normalisasi.

---

### 2.4 Protokol Validasi Matematis & Empiris Ketat (4 Pilar)

1. **Pilar 1 (Konsistensi Peringkat Antar-Metode, $16 \times 16$ Matrix):**
   - **Spearman's Rank Correlation ($\rho$)** dan **Kendall's Tau ($\tau$)** untuk kesepakatan global.
   - **Weighted Similarity Coefficient ($WS$, Sałabun & Urbaniak, 2020)** yang bersifat asimetris dan memprioritaskan akurasi puncak peringkat:
     $$WS(R_x, R_y) = 1 - \sum_{i=1}^m 2^{-R_{x_i}} \frac{|R_{x_i} - R_{y_i}|}{\max\{|1 - R_{x_i}|, |m - R_{x_i}|\}}$$

2. **Pilar 2 (Analisis Sensitivitas Bobot / *Weight Sensitivity Analysis*):**
   - **One-At-a-Time (OAT) Perturbation:** Menggeser bobot kriteria dominan $w_{j^*}$ sebesar $\delta \in \{-50\%, -40\%, -30\%, -20\%, -10\%, +10\%, +20\%, +30\%, +40\%, +50\%\}$ dengan penyesuaian proporsional bobot lain ($w_k' = w_k \cdot \frac{1 - w_{j^*}'}{1 - w_{j^*}}$); mengukur kurva stabilitas Spearman $\rho$, $WS$, dan retensi Top-10.
   - **Monte Carlo Dirichlet Simulation ($S = 1.000$ Skenario Acak):** Menarik sampel bobot $\mathbf{w}^{(s)} \sim \text{Dirichlet}(\alpha \cdot \mathbf{w}^{(\text{Hyb-Geo})})$ dengan $\alpha \in \{10, 50, 100\}$ (tingkat ketidakpastian tinggi, sedang, rendah); melaporkan distribusi $\rho$, $WS$, dan *Top-K Rank Acceptability Index* $P(R_i \le K)$.

3. **Pilar 3 (Uji Ketahanan Pembalikan Peringkat / *Rank-Reversal Robustness Test*):**
   Dijalankan secara sistematis pada panel evaluasi terkontrol ($m = 50$ alternatif terstratifikasi: 25 sehat + 25 bangkrut):
   - **Protokol A (Sequential Worst-Alternative Deletion):** Hapus alternatif peringkat terakhir secara berurutan (10 iterasi bertingkat); catat setiap kejadian perubahan urutan relatif di antara alternatif yang tersisa (**Pairwise Rank-Reversal Rate %**, **Top-10 Order Preservation %**, dan **Mean Rank Displacement**).
   - **Protokol B (Stochastic Non-Top-10 Subset Removal):** Hapus acak $5\%$, $10\%$, dan $20\%$ alternatif di luar Top-10 (50 ulangan per level) untuk membandingkan stabilitas aljabar MOORA vs MABAC vs MARCOS vs TOPSIS.

4. **Pilar 4 (Validasi Eksternal *Ground-Truth* Bisnis / *Label-Free Ranking*):**
   - Pada **UCI 572** (`Bankrupt?` $\in \{0,1\}$, di mana skor kesehatan finansial MCDM yang lebih rendah memprediksi risiko kebangkrutan lebih tinggi): hitung **ROC-AUC**, **PR-AUC**, **Bottom-5%, Bottom-10% & Bottom-20% Distress Capture Rate**, **Lift**, serta **95% Bootstrap CI (1.000 iterasi)** untuk seluruh 16 kombinasi Hybrid MCDM (ditambah `Hybrid_Lin` dan uji signifikansi *paired bootstrap* antar-model).
   - Bandingkan transparansi dan performa *label-free* Hybrid MCDM terhadap *reference supervised baseline* (*10-Fold CV Logistic Regression* dan *Random Forest*).

---

## 3. Struktur Tabel & Figur Publikasi (7 Tabel & 7 Figur 300 DPI)

### Daftar Tabel Eksperimen (`outputs/tables/`)
1. **Table 1 (`table1_criteria_descriptives.csv`):** Deskripsi Kriteria Keputusan ($\Omega_b$ vs $\Omega_c$) dan Statistik Deskriptif (Win. Median, Healthy Median, Bankrupt Median, Mann-Whitney $p$, Single-Criterion ROC-AUC).
2. **Table 2 (`table2_objective_weights.csv`):** Komparasi Vektor Bobot Objektif (Shannon Entropy, CRITIC, MEREC, Hybrid Geometric Consensus, Hybrid Linear, dan Panel-50).
3. **Table 3 (`table3_panel50_rankings.csv`):** Peringkat & Skor Akhir Alternatif pada Panel Evaluasi ($m = 50$) untuk MOORA, MABAC, MARCOS, dan TOPSIS.
4. **Table 4A & 4B (`table4a_rank_agreement_summary.csv`, `table4b_normalization_sensitivity.csv`):** Kesepakatan Peringkat Antar-Metode (Spearman $\rho$, Kendall $\tau$, Sałabun $WS$) serta Uji Sensitivitas Teknik Normalisasi (Vector vs Min-Max vs Linear Ratio).
5. **Table 5A & 5B (`table5a_oat_sensitivity.csv`, `table5b_montecarlo_dirichlet.csv`):** Analisis Sensitivitas Bobot OAT Perturbation ($\pm 10\%$ s.d. $\pm 50\%$) dan Simulasi Monte Carlo Dirichlet ($S = 1.000$ skenario pada $\alpha \in \{10, 50, 100\}$).
6. **Table 6 (`table6_rank_reversal.csv`):** Hasil *Rank-Reversal Robustness Test* (Sequential Worst Deletion & Stochastic 5%/10%/20% Deletion) untuk MOORA, MABAC, MARCOS, dan TOPSIS.
7. **Table 7 (`table7_external_ground_truth.csv`):** Validasi Eksternal terhadap *Ground-Truth* Bisnis untuk Seluruh 16 Kombinasi Hybrid MCDM vs Baseline *Supervised* (*10-Fold CV Logistic Regression* & *Random Forest*).

### Daftar Figur Publikasi (7 Figur, 300 DPI, Ramah Cetak Hitam-Putih)
1. **Figure 1 (`fig1_hybrid_mcdm_architecture.png`):** Diagram Arsitektur Matematis Hybrid MCDM & Protokol Validasi 4-Pilar.
2. **Figure 2 (`fig2_objective_weights_and_corr.png`):** Grafik Perbandingan Distribusi Bobot Objektif dan Heatmap Korelasi Antar-Kriteria.
3. **Figure 3 (`fig3_rank_agreement_16x16.png`):** Heatmap Korelasi Peringkat $16 \times 16$ (Spearman $\rho$ & Sałabun $WS$).
4. **Figure 4 (`fig4_normalization_sensitivity.png`):** Analisis Dampak Normalisasi (Vector vs Min-Max vs Linear Ratio) terhadap Stabilitas Peringkat.
5. **Figure 5 (`fig5_weight_sensitivity_oat_mc.png`):** Kurva *One-At-a-Time Weight Sensitivity* ($\pm 10\%$ s.d. $\pm 50\%$) dan Distribusi Monte Carlo Dirichlet ($\alpha = 10$ dan $\alpha = 50$).
6. **Figure 6 (`fig6_rank_reversal_robustness.png`):** Grafik Ketahanan *Rank-Reversal* (Pairwise RR % & Top-10 Preservation %).
7. **Figure 7 (`fig7_external_ground_truth_validation.png`):** Validasi Eksternal *Ground-Truth* (Kurva ROC & *Cumulative Bankruptcy Capture Gain* untuk model *Label-Free* Hybrid Geometric MCDM vs baseline *10-Fold CV*).

---

## 4. Lingkungan Komputasi & Struktur Skrip Reproducible

- **Lingkungan Python:** Teruji pada CPython `3.12.16` (`.venv`) dengan pustaka `numpy`, `scipy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, dan `pyarrow` (`requirements.txt`). Seluruh formulasi Entropy, CRITIC, MEREC, Hybrid Weights, MOORA, MABAC, MARCOS, TOPSIS, Sałabun $WS$, Monte Carlo Dirichlet, dan *Rank-Reversal* diimplementasikan langsung dari persamaan matematis asli di `src/mcdm_core.py` tanpa pustaka MCDM eksternal.
- **Struktur Skrip (`src/`):**
  - `src/config.py`: Konfigurasi portabel berbasis direktori repositori, spesifikasi 10 kriteria kanonis, dan checksum SHA-256 dataset.
  - `src/mcdm_core.py`: Implementasi aljabar murni seluruh metode pembobotan, pemeringkatan, normalisasi, dan metrik kesepakatan peringkat.
  - `src/01_ingest_and_audit.py`: Verifikasi SHA-256 `taiwanese_bankruptcy.csv`, audit statistik 10 kriteria, dan konstruksi panel terkontrol ($m = 50$).
  - `src/02_objective_weights.py`: Perhitungan Entropy, CRITIC, MEREC, Hybrid Linear, Hybrid Geometric, uji optimalitas barycenter, serta uji sensitivitas $\varepsilon$ dan *winsorization*.
  - `src/03_mcdm_ranking_and_norm.py`: Eksekusi 16 kombinasi Hybrid MCDM + `Hybrid_Lin`, kesepakatan $16 \times 16$, audit normalisasi, dan pencatatan latensi skala penuh ($m = 6.819$).
  - `src/04_sensitivity_and_rank_reversal.py`: OAT $\pm 10\%..50\%$, Monte Carlo Dirichlet ($S = 1.000$), dan *Rank-Reversal* (Sequential & Stochastic).
  - `src/05_external_ground_truth.py`: Evaluasi ROC-AUC, PR-AUC, Bottom-K% Capture/Lift, Bootstrap 95% CI, uji signifikansi berpasangan, dan perbandingan *10-Fold CV* baseline *supervised*.
  - `src/06_generate_figures.py`: Ekspor 7 figur publikasi 300 DPI (serta dukungan ekspor EPS vektor untuk keperluan produksi LaTeX ORD).
  - `src/run_all.py`: Menjalankan skrip `01` hingga `06` secara berurutan dan menyimpan `outputs/tables/run_manifest.json`.
- **Judul Resmi Artikel (ORD):** *"Comparative Objective Weighting and Compromise Multi-Criteria Optimization Framework with Sensitivity and Rank Reversal Analysis for Strategic Digital Business Decisions"*.
