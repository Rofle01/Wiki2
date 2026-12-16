# Wiki2 — 倚天2 | Metin2 Etkinlik Karar Motorları

> **%100 istemci-taraflı, sıfır-sunuculu, matematiksel olarak doğrulanmış 6 Metin2 etkinlik karar motoru.**
> Exact Dynamic Programming, Kesin Bayes İnanç Takibi, Expectimax ve damıtılmış ONNX değer ağları doğrudan tarayıcıda (WebAssembly + Web Worker) çalışır.

- **Sıfır Backend & Sıfır Telemetri:** Tüm hesaplama kullanıcının tarayıcısında gerçekleşir; sunucuya veri gitmez.
- **Temiz & Oyun-Dışı Yardımcı:** Oyun istemcisine dokunmaz, bellek okumaz, otomatik tıklama/makro içermez. Yalnızca kullanıcının girdiği oyun durumuna göre matematiksel olarak optimal hamleyi hesaplar.
- **Python ↔ Web 1:1 Doğrulama:** Her web çözücüsü (`web/events/<slug>/`), bağımsız bir Python referans motoru (`engines/<slug>/`), birim testleri (`tests/`) ve sabit seed'li tekrarlanabilir benchmark'lar (`scripts/run_benchmarks.py`) ile doğrulanır.

---

## 6 Aktif Motor & Tekrarlanabilir Sonuçlar

| Etkinlik | Bot | Algoritma | Web Boyutu | Büyük Ölçekli Benchmark | Tekrarlanabilir Hızlı Doğrulama (`scripts/run_benchmarks.py`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Balık Yapbozu** (`balik`) | `YABBY` | $2^{24}$ Exact GPU DP + True Dinkelbach ($\rho^* = 0.1350808$) $\rightarrow$ ConvResNet ONNX + 180° TTA | 681.8 KB ONNX | **15.69** hamle · **18.45%** Altın B · **133.27** açılış/1000 sandık *(2k oyun, seed=42)* | 300 oyun: **14.96** hamle · **1.34 ms/hamle** |
| **İmparatorluk Okeyi** (`okey`) | `YANCI` | $S_3$ renk-kanonik ConvNet + Exact Endgame DP ($u \le 6/7$) + 1-Ply CRN Expectimax | 1.74 MB ONNX | Deep: **12.60%** Altın ($\ge 400$) · **78.55%** Gümüş+ ($\ge 300$) · **326.45** ort. *(2k oyun, seed=42)* | 100 oyun (Fast): **77.0%** Gümüş+ · **5.40 ms/hamle** |
| **Kralı Yakala** (`krali-yakala`) | `YARGI` | $\binom{25}{3}=2{,}300$ üçlü kesin Bayes + Shannon Entropi + Hand-5 1D Knapsack DP + CRN Rollout | Saf JS + Worker | Deep `p_gold`: **47.05%** Altın ($\ge 550$), **525.64** ort. · Deep `max`: **527.44** ort. *(2k oyun, seed=42)* | 1k oyun (Fast): **42.4%** Altın · **0.16 ms/hamle** |
| **Kâhin Yarışması** (`kahin`) | `KÂHİN` | 323 kanonik inanç faktörizasyonu + Exact Expectimax + 80 kayıtlı açılış tablosu | Saf JS + 1 KB JSON | NPC başlarken: **5.587** jeton (**61.61%** galibiyet) · `K=5`: **69.61%** galibiyet *(100k CRN oyun)* | 1k oyun: **5.592** jeton (NPC) · **5.078** karma |
| **Yutnori** (`yutnori`) | `YAZGI` | 190.474 durumlu Katmanlı Bellman MDP $\rightarrow$ damıtılmış ONNX + 1-adım kesin ileri bakış | 1.70 MB ONNX | ONNX: **35.78%** Altın · **79.35%** Gümüş+ *(Exact MDP'den sapma $\le 0.16\text{ pp}$, 20k CRN)* | 400 oyun: **78.5%** Gümüş+ · **0.16 ms** (batch=12) |
| **Canavar Üçlüsü** (`canavar-uclusu`) | `YANKI` | 715 kanonik durum / 6.159 iç düğüm Exact Bellman DP | Saf JS (0 ağırlık) | Exact DP: **85.21%** Altın ($\le 16$ tur) · **100.00%** Gümüş+ · **15.910** tur *(50k CRN)* | 1k oyun: **85.3%** Altın · **100.0%** Gümüş+ · **15.921** tur |

> Tüm matematiksel formülasyonlar, çapraz denetim & kalibrasyon günlüğü ve ayrıntılı tablolar için [docs/ALGORITHMS_AND_BENCHMARKS.md](docs/ALGORITHMS_AND_BENCHMARKS.md) dosyasına, makine-okunabilir özet için [web/llms.txt](web/llms.txt) ve [benchmarks/reproducible_summary.json](benchmarks/reproducible_summary.json) dosyalarına bakın.

---

## Nasıl Kullanılır? Neye Göre Kullanılır?

### 1. Oyuncu Olarak (Tarayıcıda Sıfır Kurulum)
Her çözücü iki mod sunar: **Çözücü Modu** (canlı oyunun yanında hamle önerisi almak için) ve **Oyun / Simülasyon Modu** (pratik yapmak ve karar kalitenizi ölçmek için).

- **Hedefe göre seçim yapın:**
  - **Balık Yapbozu:** Uzun vadeli sandık/saat verimi için **Farm (`R - ρ*t`)**, tek tahtada maksimum ödül için **EV** modunu kullanın.
  - **İmparatorluk Okeyi:** Hızlı tur için **Hızlı (0-Ply + Exact DP)**, kritik ellerde en yüksek kesinlik için **Derin Analiz (1-Ply Expectimax + u≤7 Exact DP)** modunu seçin; hedefi (`Altın ≥400`, `Gümüş ≥300`, `Maks Puan`, `500+`) sandık stratejinize göre belirleyin.
  - **Kralı Yakala:** **Hızlı Mod** (<1 ms) seri farm içindir; **Derin Analiz (CRN Rollout)** yüksek skor/Altın Sandık kovalarken kritik turlarda açılır.
  - **Kâhin Yarışması:** Uzun vadede en fazla jeton için **Maks. Jeton**, belirli eşik kovalıyorsanız **Hedef Jeton (`K=4..12`)** seçin. *(Siz başlarken Exchangeability Teoremi gereği tüm kartlar matematiksel olarak eşittir.)*
  - **Yutnori:** 220+ Altın kupa için **Altın**, güvenli 150+ Gümüş+ için **Gümüş** hedefini seçin; motor hem **zar menüsü seçimini** hem **taş hamlesini** önerir.
  - **Canavar Üçlüsü:** 16 tur altında Altın için **Altın**, ortalama tur sayısını düşürmek için **Min Tur** modunda açılan kartları klavyeden `1–9` ile girin.
- **Hız için kısayollar:** Her çözücünün sol alt köşesinde klavye kısayol kartı bulunur (`Z`/Backspace geri al, `Esc` yeni oyun, `T` Ejderha Simya teması, `M` ses).

### 2. Geliştirici / Araştırmacı Olarak (Yerel Çalıştırma & Doğrulama)

```powershell
# 1. Kurulum
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt

# 2. Tüm birim ve site bütünlüğü testlerini çalıştır (68 test)
pytest -q

# 3. Statik manifest, asset, _headers ve Python-JS 1:1 senkron doğrulaması
python scripts/validate_site.py

# 4. 6 motorun tamamında tek-komutlu tekrarlanabilir benchmark (~45 sn)
python scripts/run_benchmarks.py --mode quick
# Daha geniş örneklem için:
python scripts/run_benchmarks.py --mode full

# 5. Yerel web önizleme sunucusu (http://localhost:8080/)
python scripts/serve_local.py
```

### 3. Katkıcı Olarak (Yeni Etkinlik Ekleme)
Proje **tek gerçek kaynak (`web/shared/events.js`)** ve **eşit derinlik (`web/events/<slug>/index.html`)** mimarisiyle tasarlanmıştır. Yeni bir Metin2 etkinliği eklerken eski çözücü sayfalarına dokunulmaz. Tüm kurallar ve 6 adımlı checklist [AGENTS.md](AGENTS.md) içindedir.

---

## Klasör Yapısı

```text
.
├── AGENTS.md                           # Mimari anayasa, Solver Contract & yeni etkinlik checklist'i
├── README.md                           # Proje özeti, kullanım rehberi ve benchmark tablosu
├── LICENSE                             # MIT lisansı (yalnızca özgün kod, dokümantasyon ve ONNX modelleri)
├── THIRD_PARTY_NOTICES.md              # Lisans kapsamı & üçüncü taraf oyun varlıkları bildirimi
├── requirements.txt                    # Python bağımlılıkları (numpy, onnxruntime, pytest, opencv-python-headless, mss, torch)
├── benchmarks/
│   └── reproducible_summary.json       # scripts/run_benchmarks.py ile üretilen tekrarlanabilir kanıt
├── docs/
│   └── ALGORITHMS_AND_BENCHMARKS.md    # Matematiksel formülasyonlar & çapraz denetim günlüğü
├── engines/                            # Her etkinlik için bağımsız Python referans motorları
│   ├── balik/                          # shapes.py, dp_solver/, distill/
│   ├── okey/                           # rules.py, model.py, endgame_dp.py, calibration.py, train_rl.py, benchmark_hybrid.py
│   ├── krali_yakala/                   # rules.py, solver.py, optimize.py, benchmark.py, best_weights.json
│   ├── kahin/                          # rules.py, belief.py, solver.py, benchmark.py
│   ├── yutnori/                        # rules.py, pc_ai.py, solver.py, model.py, train_distill.py, onnx_eval.py, prob_config.json
│   └── canavar_uclusu/                 # rules.py, solver.py, benchmark.py
├── scripts/
│   ├── run_benchmarks.py               # 6 motor tek-komutlu tekrarlanabilir benchmark runner
│   ├── validate_site.py                # Manifest, asset, _headers ve Python-JS 1:1 senkron denetçisi
│   └── serve_local.py                  # web/ kökünü yerelde sunar
├── tests/                              # 68 otomatik test (motorlar + test_site_integrity.py)
└── web/                                # TEK Cloudflare Pages statik yayın kökü
    ├── index.html                      # Ana vitrin (JSON-LD SEO + events.js'ten dinamik)
    ├── llms.txt                        # LLM & AI-Search makine-okunabilir teknik özet
    ├── robots.txt                      # Arama motoru erişim tanımı
    ├── _headers                        # /events/:slug/*.onnx immutable önbellek (BOM'suz, COEP/COOP yok)
    ├── shared/                         # events.js, hub.*, solver-theme.*, favicon.svg, assets/
    └── events/<slug>/                  # Eşit derinlikli 6 çözücü (+ .onnx / .worker.js / engine.js)
```

> **Not — Büyük Tablo Dosyaları:** `engines/balik/dp_solver/tablebase/*.npy` (~2.7 GB GPU tablebase) ve `.pth`/`.npz` eğitim ara çıktıları GitHub dosya boyutu limitleri nedeniyle `.gitignore` içindedir; istenirse `engines/balik/dp_solver/solve_dp.py` ve ilgili eğitim scriptleriyle deterministik olarak yeniden üretilebilir. Yayınlanan web modelleri (`web/events/*/*.onnx`, her biri `< 1.8 MB`) doğrudan repoda yer alır.

---

## Canlı Yayın (Cloudflare Pages)

`web/` klasörü kendi kendine tamamen yeterlidir (kök-dışı hiçbir referans barındırmaz):

```bash
npx wrangler pages deploy web --project-name=wiki2 --branch=main
```

---

## Lisans & Üçüncü Taraf Varlıklar

- Bu depodaki **özgün kaynak kodlar, dokümantasyon, testler, özel görseller** (`favicon.svg`, `bg-sanctuary.webp`) ve **eğitilmiş ONNX modelleri** (`web/events/*/*.onnx`) [MIT Lisansı](LICENSE) ile lisanslanmıştır.
- `web/shared/assets/wiki/` altındaki **62 adet Metin2 oyun/wiki görseli** **MIT lisansı kapsamı dışındadır**; ilgili görsel ve marka hakları **Webzen Inc. / Gameforge 4D GmbH**’ye aittir. Ayrıntılar için [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) dosyasına bakın.
