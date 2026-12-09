# Kurasi Dataset Publik & Desain Eksperimen Matematis Hybrid MCDM — Tema 2 BKD (Target MISRO, SINTA 2)

- **Penulis Utama:** Adi Muhamad Muhsidi, S.Si., M.Kom. (Program Studi S1 Bisnis Digital, FEB Universitas Kuningan) — rencana kolaborasi internasional dengan Dr. Satria Abadi (Universiti Pendidikan Sultan Idris, Malaysia)
- **Target Jurnal:** *Journal of Mathematics Instruction, Social Research and Opinion* (MISRO) — **SINTA 2**, e-ISSN `2962-7842`, jalur ***Applied Mathematics***, Bahasa Inggris, 10–16 halaman (judul tanpa akronim/singkatan)
- **Topik Terkunci (#2):** Hybrid Multi-Criteria Decision Making berbasis pembobotan objektif (*Shannon Entropy*, *Criteria Importance Through Intercriteria Correlation* / CRITIC, *Method based on the Removal Effects of Criteria* / MEREC, dan *Hybrid Combined Objective Weights*) $\times$ perangkingan multikriteria (MOORA, MABAC, MARCOS, TOPSIS) + analisis sensitivitas normalisasi & bobot, *rank-reversal test*, dan validasi eksternal *ground-truth* pada keputusan strategis **Bisnis Digital**
- **Status Dokumen:** Pra-Eksekusi (Kurasi & Desain Matematis — menunggu konfirmasi pilihan dataset dari penulis utama sebelum pengunduhan dataset dan eksekusi eksperimen penuh)
- **Prinsip Integritas:** Seluruh URL, status HTTP, DOI, lisensi, jumlah observasi, dan daftar nama variabel pada dokumen ini diverifikasi langsung dari API/metadata sumber resmi tanpa fabrikasi angka.

---

## 1. Kurasi 3 Opsi Dataset Publik Bereputasi (Seluruhnya Terverifikasi HTTP 200 Tanpa Login)

Ketiga opsi dataset berikut dipilih agar: (1) **100% berbeda** dari Tema 1 (*UCI Online Retail II*), (2) legal dan terbuka dengan lisensi **CC BY 4.0** serta DOI resmi, (3) dapat diunduh langsung secara programatik (**HTTP 200** tanpa login/token Kaggle), dan (4) mewakili 3 domain strategis Bisnis Digital yang berbeda untuk dibandingkan secara objektif.

### 1.1 Tabel Komparasi 3 Opsi Dataset Publik

| Aspek Evaluasi | Opsi 1: UCI Taiwanese Bankruptcy Prediction (ID 572) *(Rekomendasi Utama)* | Opsi 2: DataCo Smart Supply Chain (Mendeley Data v5) | Opsi 3: UCI Statlog German Credit Data (ID 144) *(+ Sub-Varian ID 350)* |
| :--- | :--- | :--- | :--- |
| **Domain Bisnis Digital** | *Digital Fintech & B2B Corporate Creditworthiness / Financial Health Ranking* | *Digital E-Commerce Supply Chain & Product Category / Fulfillment Ranking* | *Digital Micro-Credit & MSME Financing Eligibility Ranking* |
| **Sumber Resmi & URL** | UCI ML Repository: [archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction](https://archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction) | Mendeley Data v5: [data.mendeley.com/datasets/8gx2fvg2k6/5](https://data.mendeley.com/datasets/8gx2fvg2k6/5) | UCI ML Repository: [archive.ics.uci.edu/dataset/144/statlog+german+credit+data](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) |
| **Direct Download & Status HTTP** | `https://archive.ics.uci.edu/static/public/572/data.csv` (**HTTP 200** terverifikasi) | `https://data.mendeley.com/public-files/datasets/8gx2fvg2k6/files/72784be5-36d3-44fe-b75d-0edbf1999f65/file_downloaded` (**HTTP 200**, `95.910.149` bytes) | `https://archive.ics.uci.edu/static/public/144/data.csv` (**HTTP 200** terverifikasi) |
| **DOI & Sitasi Asli** | DOI Dataset: `10.24432/C5004D`; Paper asli: Liang et al. (2016), *European Journal of Operational Research*, 252(2), 561–572, DOI: `10.1016/j.ejor.2016.01.012` | DOI Dataset: `10.17632/8gx2fvg2k6.5` (Constante, Silva, & Pereira, 2019, Mendeley Data) | DOI Dataset: `10.24432/C5NC77` (Hofmann, 1994); *[Sub-varian ID 350: DOI `10.24432/C55S3H`, Yeh & Lien (2009), ESWA `10.1016/j.eswa.2007.12.020`]* |
| **Lisensi** | **CC BY 4.0** | **CC BY 4.0** | **CC BY 4.0** |
| **Skala Data & Missing Values** | **6.819** perusahaan, **95** fitur (**88 kontinu + 7 integer**), **0 missing values** | **180.519** transaksi, **53** kolom (~95,9 MB) $\rightarrow$ diagregasi ke ~$50$ kategori produk / ~$118$ produk | **1.000** pemohon kredit, **20** atribut (**7 integer, 11 kategorikal, 2 biner**), **0 missing values** |
| **Struktur Kriteria Benefit vs Cost** | **Sangat Ideal (100% Rasio Kontinu):** 10–12 rasio finansial murni lintas 5 pilar (Profitabilitas, Likuiditas, Solvabilitas/Leverage, Efisiensi, Arus Kas) tanpa encoding kategorikal | **Sangat Baik (Agregat E-Commerce):** 8 kriteria Benefit (Sales, Profit/Order, On-Time Rate, Volume) & Cost (Shipping Days, Late Risk, Discount Rate, Fraud/Cancel Rate) | **Terbatas secara Aljabar:** Hanya 7 atribut numerik asli; 11 atribut kategorikal perlu konversi ordinal yang rawan kritik *scaling sensitivity* |
| **Validasi Eksternal (*Ground-Truth*)** | **Sangat Kuat (Biner Eksplisit):** Status aktual `Bankrupt?` $\in \{0,1\}$ $\rightarrow$ evaluasi **ROC-AUC, PR-AUC, Bottom-K% Distress Capture & Lift** tanpa pelatihan *supervised* | **Menengah (Temporal Out-of-Time):** Validasi peringkat periode awal terhadap *realized profit* & *on-time fulfillment* periode berikutnya | **Kuat (Biner Eksplisit):** Status aktual `Good` vs `Bad` credit risk (700/300) $\rightarrow$ ROC-AUC, Precision@K, Lift |
| **Kesesuaian Jalur *Applied Mathematics* MISRO** | **Tertinggi (10/10)** — ruang fitur $\mathbb{R}$ kontinu murni, struktur multikolinearitas kaya untuk uji CRITIC vs Entropy vs MEREC, plus validasi *large-scale MCDM* + *ground-truth* | **Tinggi (8,5/10)** — sangat kuat konteks e-commerce/supply chain, namun file besar (~96 MB) dan butuh pra-agregasi yang mereduksi observasi mentah | **Sedang (7/10)** — ringan & populer, namun dominasi atribut kategorikal melemahkan elegansi aljabar normalisasi/CRITIC/MEREC |

---

### 1.2 Detail Verifikasi Tiap Opsi Dataset

#### Opsi 1: UCI Taiwanese Bankruptcy Prediction (Dataset ID 572) — *Rekomendasi Utama*
- **Provenance & Akses:** Berasal dari *Taiwan Economic Journal* (1999–2009), dipublikasikan pada *European Journal of Operational Research* (Liang, Tsai, Lu, & Shih, 2016, `10.1016/j.ejor.2016.01.012`), DOI UCI `10.24432/C5004D`, lisensi CC BY 4.0, direct CSV `https://archive.ics.uci.edu/static/public/572/data.csv` (HTTP 200).
- **Kandidat 10 Kriteria Kanonis Terverifikasi dari Metadata UCI (5 Pilar Keuangan Korporasi/Fintech):**
  - **Kriteria *Benefit* ($\Omega_b$, 6 kriteria — semakin tinggi semakin sehat):**
    1. `ROA(A) before interest and % after tax` (Profitabilitas aset)
    2. `Operating Gross Margin` (Margin laba kotor operasional)
    3. `Current Ratio` (Likuiditas jangka pendek)
    4. `Quick Ratio` (Likuiditas cepat tanpa persediaan)
    5. `Total Asset Turnover` (Efisiensi perputaran aset)
    6. `Cash flow rate` (Kekuatan arus kas operasional)
  - **Kriteria *Cost* ($\Omega_c$, 4 kriteria — semakin rendah semakin sehat):**
    7. `Debt ratio %` (Beban utang terhadap aset)
    8. `Borrowing dependency` (Ketergantungan pinjaman eksternal)
    9. `Operating Expense Rate` (Beban biaya operasional)
    10. `Interest Expense Ratio` (Beban bunga terhadap pendapatan)
  - **Target Validasi Eksternal (tidak masuk matriks MCDM!):** `Bankrupt?` ($\in \{0,1\}$).
- **Kelebihan Utama untuk MISRO:**
  1. Seluruh kriteria bertipe kontinu rasio murni (**0 nilai hilang**, **0 encoding arbitrer**), ideal untuk pembuktian matematis sifat normalisasi, dispersi Entropy, matriks korelasi CRITIC, dan efek penghapusan logaritmik MEREC.
  2. Mendukung **validasi dua skala**: *Large-Scale MCDM* pada seluruh $m = 6.819$ perusahaan (membuktikan skalabilitas komputasi & validasi *ground-truth* `ROC-AUC` / `PR-AUC` / `Bottom-10% Bankruptcy Capture`) sekaligus **Panel Terkontrol ($m = 50$ perusahaan terstratifikasi)** untuk tabel peringkat eksplisit dan uji *Rank-Reversal* sistematis di naskah 10–16 halaman.
  3. Relevan langsung dengan *Bisnis Digital* (screening kelayakan mitra/korporasi pada platform *B2B digital lending*, *supply-chain finance*, dan *fintech risk scoring* tanpa ketergantungan pelatihan *black-box ML*).
- **Keterbatasan & Mitigasi:** Terdapat outlier/skewness ekstrem pada rasio keuangan (mis. `Current Ratio`, `Operating Expense Rate`) $\rightarrow$ dimitigasi dengan *quantile winsorization* terkontrol ($[1\%, 99\%]$) + uji sensitivitas tanpa *winsorization*, serta penyeleksian kriteria bebas duplikasi sempurna (mis. hanya 1 metrik ROA dari 3 varian ROA agar uji korelasi CRITIC realistis).

#### Opsi 2: DataCo Smart Supply Chain for Big Data Analysis (Mendeley Data v5)
- **Provenance & Akses:** Mendeley Data v5, DOI `10.17632/8gx2fvg2k6.5`, CC BY 4.0, direct CSV `DataCoSupplyChainDataset.csv` (`95,91 MB`, HTTP 200) dan kamus data `DescriptionDataCoSupplyChain.csv` (`3,44 KB`, HTTP 200, 53 variabel terverifikasi).
- **Formulasi Matriks MCDM:** Agregasi 180.519 pesanan ke level **Kategori Produk E-Commerce** (`Category Name`) atau **Unit Pasar × Departemen** (`Market` × `Department Name`):
  - **Benefit ($\Omega_b$):** Total `Sales`, rata-rata `Order Profit Per Order`, rata-rata `Order Item Profit Ratio`, *On-Time Delivery Rate* (`1 - mean(Late_delivery_risk)`), volume order (`Order Id` unik).
  - **Cost ($\Omega_c$):** Rata-rata `Days for shipping (real)`, *Delivery Delay Gap* (`Days for shipping (real) - Days for shipment (scheduled)`), rata-rata `Order Item Discount Rate`, rasio status `CANCELED` + `SUSPECTED_FRAUD`.
- **Kelebihan:** Narasi e-commerce & manajemen rantai pasok digital sangat kuat dan intuitif bagi prodi S1 Bisnis Digital; mendukung validasi temporal (*out-of-time realized profit & fulfillment*).
- **Keterbatasan:** Ukuran berkas mentah ~96 MB, entitas alternatif bersifat agregat buatan (bukan entitas individual dengan label *ground-truth* biner bawaan), dan sensitif terhadap filter kategori bervolume kecil.

#### Opsi 3: UCI Statlog (German Credit Data) (Dataset ID 144) *(+ Catatan Sub-Varian ID 350)*
- **Provenance & Akses:** UCI ID 144, DOI `10.24432/C5NC77`, CC BY 4.0, direct CSV HTTP 200 (`1.000` pemohon, 20 atribut, 0 missing values, 700 Good / 300 Bad).
- **Kelebihan:** Sangat ringan (<150 KB), akrab di domain kredit mikro/UMKM digital, dan memiliki *ground-truth* risiko kredit langsung.
- **Keterbatasan:** 11 dari 20 atribut bersifat kategorikal sehingga kurang murni untuk analisis aljabar *Applied Mathematics* MISRO. *(Sub-varian alternatif bila tetap memilih domain kredit konsumen: **UCI Default of Credit Card Clients ID 350**, DOI `10.24432/C55S3H`, CC BY 4.0, direct CSV HTTP 200, $N = 30.000$, 23 fitur seluruhnya integer/numerik, rujukan Yeh & Lien 2009 ESWA `10.1016/j.eswa.2007.12.020`.)*

### 1.3 Rekomendasi Utama untuk MISRO (SINTA 2 — *Applied Mathematics*)
**Rekomendasi #1: Opsi 1 — UCI Taiwanese Bankruptcy Prediction (ID 572, DOI `10.24432/C5004D`).**
Alasan penentu:
1. **Paling kuat di mata reviewer *Applied Mathematics* MISRO** karena 100% kriteria rasio kontinu riil tanpa kompromi encoding kategorikal, memiliki struktur korelasi antar-kriteria nyata untuk membedah keunggulan aljabar Entropy vs CRITIC vs MEREC vs Hybrid Weights, dan langsung dapat diunduh HTTP 200 (~10 MB).
2. **Menghadirkan kontribusi validasi ganda (Internal Mathematical Stability + External Ground-Truth ROC-AUC/Lift)** pada skala besar ($m = 6.819$ perusahaan) sekaligus panel evaluasi terperinci ($m = 50$–$100$), yang melampaui jauh paper MCDM standar SINTA 3–4.
3. **Kesesuaian penuh dengan Bisnis Digital & Kolaborasi Indonesia–Malaysia:** Penilaian kesehatan finansial korporasi/mitra bisnis untuk ekosistem *fintech*, *digital supply-chain finance*, dan *automated credit screening* sangat relevan dengan *home base* S1 Bisnis Digital FEB UNIKU dan kolaborator UPSI Malaysia.

*(Alternatif bila penulis lebih mengutamakan narasi murni logistik/e-commerce tanpa ranah keuangan korporasi: **Opsi 2 — DataCo Smart Supply Chain** juga 100% siap dieksekusi via HTTP 200 Mendeley Data.)*

---

## 2. Desain Metodologi Matematis Hybrid MCDM (Standar MISRO — *Applied Mathematics*)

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
2. Transformasi afine positif ketat bila terdapat nilai $\le 0$:
   $$\tilde{x}_{ij} = \frac{x_{ij} - \min_k x_{kj}}{\max_k x_{kj} - \min_k x_{kj}} + \varepsilon, \quad \varepsilon = 10^{-4}$$
   *(Dilengkapi uji stabilitas parameter $\varepsilon \in \{10^{-6}, 10^{-4}, 10^{-2}\}$ sebagai bukti kekokohan numerik).*

---

### 2.2 Empat Skema Pembobotan Objektif (3 Tunggal + 1 Hybrid Consensus)

Seluruh vektor bobot $\mathbf{w} = (w_1, \dots, w_n)^\top$ berada pada simpleks probabilitas $\Delta^{n-1} = \{\mathbf{w} \in \mathbb{R}_{>0}^n : \sum_{j=1}^n w_j = 1\}$.

1. **W1 — Shannon Entropy (Sensitivitas Dispersi Informasi):**
   $$p_{ij} = \frac{\tilde{x}_{ij}}{\sum_{i=1}^m \tilde{x}_{ij}}, \quad e_j = -\frac{1}{\ln m} \sum_{i=1}^m p_{ij} \ln(p_{ij}), \quad d_j = 1 - e_j, \quad w_j^{(E)} = \frac{d_j}{\sum_{k=1}^n d_k}$$

2. **W2 — CRITIC (*Criteria Importance Through Intercriteria Correlation*, Diakoulaki et al., 1995):**
   Menggunakan matriks ternormalisasi Min-Max searah (benefit: $\frac{x_{ij}-x_j^{\min}}{x_j^{\max}-x_j^{\min}}$, cost: $\frac{x_j^{\max}-x_{ij}}{x_j^{\max}-x_j^{\min}}$) dengan simpangan baku $\sigma_j$ dan koefisien korelasi Pearson $r_{jk}$ antar-kriteria:
   $$C_j = \sigma_j \sum_{k=1}^n (1 - r_{jk}), \quad w_j^{(C)} = \frac{C_j}{\sum_{l=1}^n C_l}$$
   *Karakteristik matematis:* Menghukum kriteria yang saling berkorelasi tinggi (redundan) sekaligus menghargai kontras variabilitas tinggi.

3. **W3 — MEREC (*Method based on the Removal Effects of Criteria*, Keshavarz-Ghorabaee et al., 2021):**
   Normalisasi searah biaya (bernilai pada $(0,1]$):
   $$n_{ij}^x = \begin{cases} \dfrac{\min_k \tilde{x}_{kj}}{\tilde{x}_{ij}}, & j \in \Omega_b \\[8pt] \dfrac{\tilde{x}_{ij}}{\max_k \tilde{x}_{kj}}, & j \in \Omega_c \end{cases}$$
   Kinerja keseluruhan alternatif $S_i$ dan kinerja setelah penghapusan kriteria ke-$j$ ($S'_{ij}$):
   $$S_i = \ln\!\left(1 + \frac{1}{n}\sum_{k=1}^n |\ln(n_{ik}^x)|\right), \quad S'_{ij} = \ln\!\left(1 + \frac{1}{n}\sum_{k \neq j} |\ln(n_{ik}^x)|\right)$$
   $$E_j = \sum_{i=1}^m |S'_{ij} - S_i|, \quad w_j^{(M)} = \frac{E_j}{\sum_{k=1}^n E_k}$$
   *Karakteristik matematis:* Berbasis efek kausal penghapusan kriteria terhadap fungsi utilitas non-linear logaritmik, bukan sekadar varians marjinal.

4. **W4 — Hybrid Combined Objective Weights (Kebaruan Matematis Inti untuk MISRO):**
   Karena Entropy (dispersi), CRITIC (kontras-konflik korelasi), dan MEREC (efek penghapusan logaritmik) menangkap tiga sifat aljabar yang saling melengkapi, diusulkan formulasi **Multiplicative Geometric Consensus (MGC)**:
   $$w_j^{(\text{Hyb-Geo})} = \frac{\left(w_j^{(E)} \cdot w_j^{(C)} \cdot w_j^{(M)}\right)^{1/3}}{\sum_{k=1}^n \left(w_k^{(E)} \cdot w_k^{(C)} \cdot w_k^{(M)}\right)^{1/3}}$$
   *Proposisi Matematis yang Dibuktikan & Diuji di Manuskrip:*
   - Pada simpleks $\Delta^{n-1}$, bobot **rata-rata aritmetik** $\mathbf{w}^{(\text{Hyb-Lin})} = \frac{1}{3}(\mathbf{w}^{(E)}+\mathbf{w}^{(C)}+\mathbf{w}^{(M)})$ adalah solusi unik minimisasi deviasi kuadratik Euclidean $\arg\min_{\mathbf{w} \in \Delta^{n-1}} \sum_{t} \|\mathbf{w}-\mathbf{w}^{(t)}\|_2^2$, sedangkan **konsensus geometrik** $\mathbf{w}^{(\text{Hyb-Geo})}$ meminimalkan rata-rata divergensi Kullback-Leibler (*information-theoretic barycenter*) $\arg\min_{\mathbf{w} \in \Delta^{n-1}} \frac{1}{3}\sum_t D_{\text{KL}}(\mathbf{w} \parallel \mathbf{w}^{(t)})$ dan mencegah satu metode ekstrem mendominasi bobot final. Keduanya dibandingkan secara empiris!

---

### 2.3 Empat Metode Perangkingan Multikriteria & Uji Dampak Normalisasi

Masing-masing dari 4 skema bobot dipasangkan dengan 4 metode perangkingan (**16 kombinasi Hybrid MCDM**):

1. **R1 — MOORA (*Ratio System*, Brauers & Zavadskas, 2006):**
   $$r_{ij}^{\text{vec}} = \frac{x_{ij}}{\sqrt{\sum_{i=1}^m x_{ij}^2}}, \quad y_i^{\text{MOORA}} = \sum_{j \in \Omega_b} w_j r_{ij}^{\text{vec}} - \sum_{j \in \Omega_c} w_j r_{ij}^{\text{vec}}$$
2. **R2 — MABAC (*Multi-Attributive Border Approximation Area Comparison*, Pamučar & Ćirović, 2015):**
   Normalisasi Min-Max searah $r_{ij}^{\text{mm}} \in [0,1]$, matriks tertimbang $v_{ij} = w_j(r_{ij}^{\text{mm}} + 1)$, vektor *Border Approximation Area* $g_j = \left(\prod_{i=1}^m v_{ij}\right)^{1/m}$, matriks jarak $q_{ij} = v_{ij} - g_j$, skor akhir $S_i^{\text{MABAC}} = \sum_{j=1}^n q_{ij}$.
3. **R3 — MARCOS (*Measurement of Alternatives and Ranking according to Compromise Solution*, Stević et al., 2020):**
   Matriks diperluas dengan solusi Anti-Ideal ($AAI_j$) dan Ideal ($AI_j$); normalisasi rasio linear $n_{ij} = x_{ij}/x_{ai,j}$ ($j \in \Omega_b$) atau $n_{ij} = x_{ai,j}/x_{ij}$ ($j \in \Omega_c$); agregasi $S_i = \sum_j w_j n_{ij}$; derajat utilitas $K_i^- = S_i/S_{aai}$ dan $K_i^+ = S_i/S_{ai}$; fungsi utilitas $f(K_i^-) = \frac{K_i^+}{K_i^+ + K_i^-}$, $f(K_i^+) = \frac{K_i^-}{K_i^+ + K_i^-}$; skor kompromi:
   $$f(K_i)^{\text{MARCOS}} = \frac{K_i^+ + K_i^-}{1 + \frac{1-f(K_i^+)}{f(K_i^+)} + \frac{1-f(K_i^-)}{f(K_i^-)}}$$
4. **R4 — TOPSIS (Baseline Klasik, Hwang & Yoon, 1981):**
   Normalisasi vektor $v_{ij} = w_j r_{ij}^{\text{vec}}$, jarak Euclidean ke solusi ideal positif ($D_i^+$) dan negatif ($D_i^-$), skor kedekatan relatif $CC_i^{\text{TOPSIS}} = \frac{D_i^-}{D_i^+ + D_i^-}$.

- **Audit Sensitivitas Teknik Normalisasi:** Pada skema bobot terbaik ($\mathbf{w}^{(\text{Hyb-Geo})}$), uji silang ketiga teknik normalisasi (**Vector**, **Min-Max**, **Linear Max-Min Ratio**) untuk mengukur sensitivitas peringkat spesifik terhadap operator normalisasi (sebuah isu fundamental dalam *Applied Mathematics* MCDM).

---

### 2.4 Protokol Validasi Matematis & Empiris Ketat (4 Pilar)

1. **Pilar 1 — Konsistensi Peringkat Antar-Metode ($16 \times 16$ Matrix):**
   - **Spearman's Rank Correlation ($\rho$)** & **Kendall's Tau ($\tau$)** untuk kesepakatan global.
   - **Weighted Similarity Coefficient ($WS$, Sałabun & Urbaniak, 2020)** yang bersifat asimetris dan memprioritaskan akurasi puncak peringkat (sangat relevan untuk keputusan seleksi Top-$K$ Bisnis Digital):
     $$WS(R_x, R_y) = 1 - \sum_{i=1}^m 2^{-R_{x_i}} \frac{|R_{x_i} - R_{y_i}|}{\max\{|1 - R_{x_i}|, |m - R_{x_i}|\}}$$

2. **Pilar 2 — Analisis Sensitivitas Bobot (*Weight Sensitivity Analysis*):**
   - **One-At-a-Time (OAT) Perturbation:** Menggeser bobot kriteria dominan $w_{j^*}$ sebesar $\delta \in \{-50\%, -40\%, -30\%, -20\%, -10\%, +10\%, +20\%, +30\%, +40\%, +50\%\}$ dengan penyesuaian proporsional bobot lain ($w_k' = w_k \cdot \frac{1 - w_{j^*}'}{1 - w_{j^*}}$); mengukur kurva stabilitas Spearman $\rho$, $WS$, dan pergeseran Top-10.
   - **Monte Carlo Dirichlet Simulation ($S = 1.000$ Skenario Acak):** Menarik sampel bobot $\mathbf{w}^{(s)} \sim \text{Dirichlet}(\alpha \cdot \mathbf{w}^{(\text{Hyb})})$ dengan $\alpha \in \{10, 50, 100\}$ (tingkat ketidakpastian tinggi, sedang, rendah); melaporkan distribusi $\rho$, $WS$, dan *Top-K Rank Acceptability Index* $P(R_i \le K)$.

3. **Pilar 3 — Uji Ketahanan Pembalikan Peringkat (*Rank-Reversal Robustness Test*):**
   Dijalankan secara sistematis pada panel evaluasi terkontrol ($m = 100$ alternatif terstratifikasi):
   - **Protokol A (Sequential Worst-Alternative Deletion):** Hapus alternatif peringkat terakhir secara berurutan (10 iterasi bertingkat); catat setiap kejadian perubahan urutan relatif di antara alternatif yang tersisa (**Pairwise Rank-Reversal Rate %**, **Top-10 Order Preservation %**, dan **Mean Rank Displacement**).
   - **Protokol B (Stochastic Non-Optimal Subset Removal):** Hapus acak $5\%$, $10\%$, dan $20\%$ alternatif di luar Top-10 (50 ulangan per level) untuk membandingkan stabilitas aljabar MOORA vs MABAC vs MARCOS vs TOPSIS.

4. **Pilar 4 — Validasi Eksternal *Ground-Truth* Bisnis (Zero-Shot Objective Ranking):**
   - Pada **UCI 572** (`Bankrupt?` $\in \{0,1\}$, di mana skor kesehatan finansial MCDM yang lebih rendah memprediksi risiko kebangkrutan lebih tinggi): hitung **ROC-AUC**, **PR-AUC**, **Bottom-10% & Bottom-20% Distress Capture Rate**, **Lift**, serta **95% Bootstrap CI (1.000 iterasi)** untuk seluruh 16 kombinasi Hybrid MCDM (dan uji perbedaan signifikansi antar-kombinasi).
   - Bandingkan transparansi & performa *unsupervised/zero-shot* Hybrid MCDM terhadap *reference supervised baseline* (Logistic Regression 5-Fold CV) untuk mendiskusikan *trade-off* akurasi vs interpretabilitas matematis bebas pelatihan ulang bagi pembuat keputusan Bisnis Digital!

---

## 3. Rencana Tabel & Figur Publikasi Standar MISRO (10–16 Halaman, 300 DPI)

### Daftar Tabel Publikasi (7 Tabel)
1. **Table 1:** Deskripsi Kriteria Keputusan ($\Omega_b$ vs $\Omega_c$) dan Statistik Deskriptif Matriks Keputusan (Mean, SD, Median, IQR, Skewness) pada Dataset Terpilih.
2. **Table 2:** Komparasi Vektor Bobot Objektif — Shannon Entropy, CRITIC, MEREC, Hybrid Linear, dan Hybrid Geometric Consensus (beserta koefisien variasi bobot & korelasi antar-vektor bobot).
3. **Table 3:** Sampel Peringkat & Skor Akhir Top-10 dan Bottom-10 Alternatif pada Panel Evaluasi ($m=100$) untuk MOORA, MABAC, MARCOS, dan TOPSIS (menggunakan Hybrid Geometric Weights).
4. **Table 4:** Matriks Kesepakatan Peringkat Antar-Metode (Spearman $\rho$, Kendall $\tau$, dan Sałabun $WS$) serta Hasil Uji Sensitivitas Teknik Normalisasi (Vector vs Min-Max vs Linear Ratio).
5. **Table 5:** Ringkasan Analisis Sensitivitas Bobot — OAT Perturbation ($\pm 10\%$ s.d. $\pm 50\%$) dan Simulasi Monte Carlo Dirichlet ($S = 1.000$ skenario pada $\alpha \in \{10, 50, 100\}$).
6. **Table 6:** Hasil *Rank-Reversal Robustness Test* (Sequential Worst Deletion & Stochastic 5%/10%/20% Deletion) untuk MOORA, MABAC, MARCOS, dan TOPSIS.
7. **Table 7:** Validasi Eksternal terhadap *Ground-Truth* Bisnis untuk Seluruh 16 Kombinasi Hybrid MCDM (ROC-AUC [95% CI], PR-AUC, Bottom-10% & Bottom-20% Capture Rate, Lift) vs Baseline *Supervised*.

### Daftar Figur Publikasi (7 Figur, 300 DPI, Ramah Cetak Hitam-Putih, 100% Bahasa Inggris)
1. **Figure 1:** Diagram Arsitektur Matematis Hybrid MCDM & Protokol Validasi 4-Pilar.
2. **Figure 2:** Grafik Perbandingan Distribusi Bobot Objektif (Entropy, CRITIC, MEREC, Hybrid Geometric) dan Heatmap Korelasi Antar-Kriteria (menjelaskan mekanisme penalti redundansi CRITIC).
3. **Figure 3:** Heatmap Korelasi Peringkat $16 \times 16$ (Spearman $\rho$ pada segitiga bawah & Sałabun $WS$ pada segitiga atas).
4. **Figure 4:** Analisis Dampak Normalisasi (Vector vs Min-Max vs Linear Ratio) terhadap Stabilitas Peringkat ($WS$ & pergeseran Top-10).
5. **Figure 5:** Kurva *One-At-a-Time Weight Sensitivity* ($\pm 10\%$ s.d. $\pm 50\%$) dan Distribusi Monte Carlo Dirichlet ($S = 1.000$ skenario) untuk MOORA, MABAC, MARCOS, dan TOPSIS.
6. **Figure 6:** Grafik Ketahanan *Rank-Reversal* (Rank-Reversal Rate % & Top-10 Preservation % pada penghapusan bertingkat dan penghapusan acak 5%/10%/20%).
7. **Figure 7:** Validasi Eksternal *Ground-Truth* — Kurva ROC & *Cumulative Distress Capture Gain* (Bottom-K%) untuk 4 Ranking Methods terbaik pada Hybrid Geometric Weights.

---

## 4. Kesiapan Lingkungan & Rencana Skrip Reproducible (Pasca-Konfirmasi Dataset)

- **Lingkungan Python:** Dapat langsung memanfaatkan lingkungan Python 3.12 terisolasi (`.venv` proyek atau venv baru via `uv 0.13.7`) yang sudah terbukti lancar di mesin lokal (Intel Core i7-7700, RAM 31,9 GB, free disk >25 GB). Tidak diperlukan paket eksternal yang belum teruji; seluruh formulasi Entropy, CRITIC, MEREC, Hybrid Weights, MOORA, MABAC, MARCOS, TOPSIS, Sałabun $WS$, Monte Carlo Dirichlet, dan *Rank-Reversal* akan diimplementasikan secara **transparan dari persamaan matematis asli (pure `numpy`/`scipy`/`pandas`)** agar bebas *black-box library* dan dapat diaudit baris demi baris oleh reviewer MISRO.
- **Rencana Struktur Skrip (`src/` setelah penulis mengonfirmasi dataset):**
  - `src/01_download_and_prepare.py` — Unduh otomatis HTTP 200 + verifikasi SHA-256 + konstruksi matriks keputusan & panel terkontrol ($m=100$).
  - `src/02_objective_weights.py` — Implementasi eksak Entropy, CRITIC, MEREC, Hybrid Linear, dan Hybrid Geometric + uji sensitivitas $\varepsilon$.
  - `src/03_mcdm_ranking_and_norm.py` — Implementasi eksak MOORA, MABAC, MARCOS, TOPSIS (16 kombinasi) + audit normalisasi (Vector, Min-Max, Ratio).
  - `src/04_sensitivity_and_rank_reversal.py` — OAT $\pm 10\%..50\%$, Monte Carlo Dirichlet ($S=1.000$), dan *Rank-Reversal* (Sequential & Stochastic).
  - `src/05_external_ground_truth.py` — Evaluasi ROC-AUC, PR-AUC, Bottom-K% Capture/Lift, Bootstrap 95% CI, dan perbandingan *supervised* baseline.
  - `src/06_generate_figures.py` — Ekspor 7 figur 300 DPI ramah cetak hitam-putih (100% Bahasa Inggris).
- **Catatan Kepatuhan Judul MISRO:** Saat menyusun manuskrip nanti, judul wajib mengeja penuh seluruh metode tanpa akronim (misalnya: *"Comparative Mathematical Analysis of Hybrid Objective Weighting and Multi-Criteria Compromise Ranking Frameworks for Digital Corporate Risk Assessment"*).
