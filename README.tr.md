# Wiki2 — Metin2 Etkinlik Karar Motorları

[English](README.md) | **Türkçe**

[![CI](https://github.com/Rofle01/Wiki2/actions/workflows/ci.yml/badge.svg)](https://github.com/Rofle01/Wiki2/actions/workflows/ci.yml)
[![License: MIT (Kod & Modeller)](https://img.shields.io/badge/License-MIT%20(Kod%20%26%20Modeller)-blue.svg)](LICENSE)
[![Canlı Demo](https://img.shields.io/badge/Canl%C4%B1%20Demo-Uygulamay%C4%B1%20A%C3%A7-ef4444.svg)](https://yabby-2uh.pages.dev)

> **%100 istemci-taraflı, sıfır-sunuculu 6 Metin2 etkinlik karar motoru.**
> Exact Dynamic Programming, Kesin Bayes inanç takibi, Expectimax ve damıtılmış ONNX değer ağları doğrudan tarayıcıda (WebAssembly + Web Worker) çalışır.

**[▶ Canlı Demoyu Aç](https://yabby-2uh.pages.dev)** · [Algoritmalar & Benchmark’lar](docs/ALGORITHMS_AND_BENCHMARKS.md) · [Değişiklik Günlüğü](CHANGELOG.md) · [Lisans Kapsamı & Bildirimler](THIRD_PARTY_NOTICES.md)

<p align="center">
  <img src="docs/screenshots/home.png" alt="Wiki2 ana vitrin" width="49%" />
  <img src="docs/screenshots/solver-balik.png" alt="Balık Yapbozu ONNX canlı çözücü" width="49%" />
</p>

---

## Temel Tasarım İlkeleri

- **Sıfır Backend & Sıfır Telemetri:** Tüm hesaplama kullanıcının tarayıcısında gerçekleşir; sunucuya hiçbir oyun verisi gönderilmez.
- **Temiz & Oyun-Dışı Yardımcı:** Oyun istemcisine dokunmaz, bellek okumaz, otomatik tıklama/makro içermez. Yalnızca kullanıcının girdiği oyun durumuna göre optimal hamle önerisi hesaplar.
- **Kesin Çözümler ile Yaklaşım Modellerinin Net Ayrımı:**
  - **Kesin Çözücüler (Exact Solvers):** *Canavar Üçlüsü* (Exact Bellman DP), *Kâhin Yarışması* (Exact Bayes + Expectimax) ve *Kralı Yakala* (Exact $\binom{25}{3}=2{,}300$ Bayes + Hand-5 DP) öğrenilmiş ağırlık kullanmadan kesin analitik hesap yapar.
  - **Damıtılmış Sinir Ağı Yaklaşımları (Distilled ONNX):** *Balık Yapbozu*, *İmparatorluk Okeyi* ve *Yutnori*, büyük GPU DP/RL değer tablolarını `< 1.8 MB` ONNX modellerine damıtır; kritik son oyunlarda kesin DP veya 1-adım kesin ileri bakışla birleştirilir ve Common Random Numbers (CRN) simülasyonlarıyla ampirik olarak doğrulanır.
- **Çalışma-Zamanı Python ↔ Tarayıcı 1:1 Paritesi:** CI boru hattı yalnızca sabitleri değil, üretimdeki tarayıcı JS motorlarını (`web/events/*/engine.js`) Node.js üzerinden doğrudan çalıştırıp Python referans motorlarıyla karşılaştırır (`tests/test_js_python_parity.py`).

---

## 6 Aktif Motor & Tekrarlanabilir Benchmark’lar

| Etkinlik | Bot | Yöntem (Kesin vs. Damıtılmış) | Web Boyutu | Büyük Ölçekli CRN Benchmark | Hızlı Tekrarlanabilir Doğrulama (`± SE`, `scripts/run_benchmarks.py --mode quick`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Balık Yapbozu** (`balik`) | `YABBY` | $2^{24}$ GPU Exact DP + True Dinkelbach ($\rho^* = 0.1350808$) $\rightarrow$ damıtılmış ConvResNet ONNX + 180° TTA | 681.8 KB ONNX | **15.69** hamle · **18.45%** Altın B · **133.27** açılış/1k *(N=2k, seed=42)* | N=300: **14.96 ± 0.33** hamle · **18.0 ± 2.2%** Altın B · **141.7 ± 4.6** açılış/1k¹ |
| **İmparatorluk Okeyi** (`okey`) | `YANCI` | $S_3$ renk-kanonik ConvNet ONNX + Exact Son Oyun DP ($u \le 6/7$) + 1-Ply CRN Expectimax | 1.74 MB ONNX | Deep: **12.60%** Altın ($\ge 400$) · **78.55%** Gümüş+ ($\ge 300$) · **326.45** ort. *(N=2k, seed=42)* | N=100 (Fast): **77.0 ± 4.2%** Gümüş+ (`p_silver`) · **11.0 ± 3.1%** Altın (`p_gold`) |
| **Kralı Yakala** (`krali-yakala`) | `YARGI` | Kesin $\binom{25}{3}=2{,}300$ üçlü Bayes + Shannon Entropi + Hand-5 1D Knapsack DP + CRN Rollout | Saf JS + Worker | Deep `p_gold`: **47.05%** Altın ($\ge 550$), **525.64** ort. · `max`: **527.44** ort. *(N=2k, seed=42)* | N=1k (Fast): **42.4 ± 1.6%** Altın · **515.9 ± 3.5** ort. · **85.5 ± 1.1%** Gümüş+ |
| **Kâhin Yarışması** (`kahin`) | `KÂHİN` | 323 kanonik inanç durumu + Exact Expectimax + 80 kayıtlı açılış tablosu | Saf JS + 1 KB JSON | NPC başlarken: **5.587** jeton (**61.61%** galibiyet) · `K=5`: **69.61%** *(N=100k CRN)* | N=1k: **5.592** jeton (**60.8 ± 2.2%** galibiyet, NPC) · **5.078** karma |
| **Yutnori** (`yutnori`) | `YAZGI` | 190.474 durumlu Katmanlı Bellman MDP $\rightarrow$ damıtılmış ONNX + 1-adım kesin ileri bakış | 1.70 MB ONNX | ONNX: **35.78%** Altın · **79.35%** Gümüş+ *(eşleştirilmiş 20k CRN Exact MDP: 35.94% / 79.44%, fark **0.165 / 0.085 pp**)*² | N=400: **78.5 ± 2.1%** Gümüş+ (`onnx_silver`) · **34.0 ± 2.4%** Altın (`onnx_gold`) |
| **Canavar Üçlüsü** (`canavar-uclusu`) | `YANKI` | 715 kanonik durum / 6.159 iç düğüm Exact Bellman DP | Saf JS (0 ağırlık) | Exact DP: **85.21%** Altın ($\le 16$ tur) · **100.00%** Gümüş+ · **15.910** tur *(N=50k CRN)* | N=1k: **85.3 ± 1.1%** Altın · **100.0%** Gümüş+ · **15.921** ort. tur *(kesin: 15.910)* |

¹ *Balık Yapbozu (`14.96 ± 0.33` vs `15.69`):* `run_benchmarks.py` 24 hamleyi aşan %6’lık kısım dâhil **tüm** 300 tamamlanan tahtanın ortalamasını alır (yalnızca kazanılan oyun filtresi yoktur). Hamle dağılımı sağa uzun kuyruklu ($\sigma \approx 5.65$) olduğu için 300 oyunluk %95 GA (`[14.32, 15.60]`), analitik kesin ortalama (`15.57`) ve 2k ortalamasıyla (`15.69`) sonlu örneklem varyansı içinde ($z = -1.85$) örtüşür.
² *Yutnori (`0.165 pp` eşleştirilmiş CRN vs `36.35%` analitik kök):* Analitik Exact MDP kök değeri **36.35%** Altın / **79.30%** Gümüş+’tır. Aynı zar dizileriyle eşleştirilmiş 20k CRN koşusunda (`seed=20261214`) Exact MDP **35.94%** Altın / **79.44%** Gümüş+, ONNX ise **35.78%** / **79.35%** alır — gerçek damıtma farkı **0.165 pp** (Altın) ve **0.085 pp** (Gümüş+)’tir.

> Tüm matematiksel formülasyonlar, çapraz denetim günlüğü, SHA-256 model özetleri ve donanım yeniden üretim bütçeleri [docs/ALGORITHMS_AND_BENCHMARKS.md](docs/ALGORITHMS_AND_BENCHMARKS.md) ile [benchmarks/reproducible_summary.json](benchmarks/reproducible_summary.json) dosyalarındadır.

---

## Oyuncu Olarak Kullanım (Sıfır Kurulum)

**[Canlı Demoyu](https://yabby-2uh.pages.dev)** herhangi bir modern tarayıcıda açabilirsiniz. Her çözücüde **Çözücü Modu** (canlı oyunun yanında hamle önerisi) ve **Oyun / Simülasyon Modu** (pratik ve karar kalitesi ölçümü) bulunur:

- **Hedefe göre seçim yapın:**
  - **Balık Yapbozu (`YABBY`):** Uzun vadeli sandık/saat verimi için **Farm (`R - ρ·t`)**, tek tahtada maksimum ödül için **EV**.
  - **İmparatorluk Okeyi (`YANCI`):** Hızlı tur için **Hızlı (0-Ply + Exact DP)**, kritik ellerde **Derin Analiz (1-Ply Expectimax + u≤7 Exact DP)** (`Altın ≥400`, `Gümüş ≥300`, `Maks Puan`, `500+`).
  - **Kralı Yakala (`YARGI`):** Seri farm için **Hızlı** (<1 ms), yüksek skor/Altın Sandık kovalarken kritik turlarda **Derin Analiz (CRN Rollout)**.
  - **Kâhin Yarışması (`KÂHİN`):** Uzun vadede **Maks. Jeton** veya eşik için **Hedef Jeton (`K=4..12`)**. *(Oyuncu başlarken Exchangeability Teoremi gereği tüm kartlar matematiksel olarak eşittir.)*
  - **Yutnori (`YAZGI`):** 220+ için **Altın**, 150+ için **Gümüş**; hem **zar menüsü seçimini** hem **taş hamlesini** önerir.
  - **Canavar Üçlüsü (`YANKI`):** $\le 16$ tur için **Altın** veya ortalama tur için **Min Tur**; açılan kartları klavyeden `1–9` ile girin.
- **Kısayollar:** Her çözücünün sol alt köşesinde görünür (`Z`/Backspace geri al, `Esc` yeni oyun, `T` Simya teması, `M` ses).

---

## Yerel Kurulum & Doğrulama (Geliştirici / Araştırmacı)

### 1. Kurulum

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
# Opsiyonel: CUDA paketlerini indirmemek için önce CPU-only PyTorch kurabilirsiniz
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0"
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Opsiyonel bağımlılık grupları (`pyproject.toml`):** Yalnızca hafif ONNX çıkarımı için PyTorch olmadan `pip install -e ".[eval]"` kullanabilirsiniz. Gruplar: `[eval]`, `[train]`, `[dev]`.

### 2. Testler, Lint ve Benchmark

```bash
# 1. Statik manifest, asset, _headers ve Python-JS sabit senkron doğrulaması
python scripts/validate_site.py

# 2. Tüm birim testleri + canlı Node.js <-> Python çalışma-zamanı parite testleri
pytest -q

# 3. Kod stili ve lint kontrolü
ruff check engines scripts tests

# 4. 6 motorun tamamında tek-komutlu tekrarlanabilir benchmark
python scripts/run_benchmarks.py --mode quick
# Daha büyük örneklem için:
python scripts/run_benchmarks.py --mode full

# 5. Yerel statik web önizleme sunucusu (http://localhost:8080/)
python scripts/serve_local.py
```

---

## Klasör Yapısı

```text
.
├── .github/workflows/ci.yml            # Otomatik CI: Ruff, validate_site, Pytest + Node parite, HTTP 200 smoke
├── LICENSE                             # MIT Lisansı (özgün kod, dokümantasyon, özel görseller ve ONNX modelleri)
├── THIRD_PARTY_NOTICES.md              # Lisans kapsamı & üçüncü taraf oyun görselleri bildirimi
├── pyproject.toml                      # Paket metaverisi, opsiyonel gruplar ([eval]/[train]/[dev]), Ruff ayarı
├── requirements.txt                    # Çekirdek test ve çıkarım bağımlılıkları (numpy, onnxruntime, pytest, torch)
├── CHANGELOG.md                        # Sürüm geçmişi
├── CONTRIBUTING.md                     # Katkı, kurulum ve doğrulama rehberi
├── benchmarks/
│   └── reproducible_summary.json       # Sabit seed'li sonuçlar (± SE) ve ONNX SHA-256 checksum'ları
├── docs/
│   ├── ALGORITHMS_AND_BENCHMARKS.md    # Matematiksel formülasyonlar, denetim günlüğü ve hesaplama bütçeleri
│   └── screenshots/                    # Arayüz ekran görüntüleri
├── engines/                            # 6 bağımsız Python referans motoru
├── scripts/                            # run_benchmarks.py, validate_site.py, serve_local.py
├── tests/                              # Birim testleri, site bütünlüğü ve Node.js <-> Python parite testleri
└── web/                                # Kendi kendine yeterli statik yayın kökü (Cloudflare Pages)
    ├── index.html                      # Ana vitrin (shared/events.js'ten dinamik)
    ├── _headers                        # /events/:slug/*.onnx immutable önbellek (UTF-8 BOM'suz, COEP/COOP yok)
    ├── shared/                         # events.js, hub.*, solver-theme.*, favicon.svg, assets/
    └── events/<slug>/                  # Eşit derinlikli 6 çözücü (+ .onnx / .worker.js / engine.js)
```

> **Büyük Tablo & Checkpoint Notu:** `engines/balik/dp_solver/tablebase/*.npy` (~2.7 GB GPU tablebase) ve `.pth`/`.npz` eğitim ara çıktıları GitHub dosya boyutu limitleri nedeniyle `.gitignore` içindedir. İstenirse deterministik olarak yeniden üretilebilir (`engines/balik/dp_solver/solve_dp.py` ortalama 8–12 GB VRAM’li bir CUDA GPU’da ~2–5 dakikada tamamlanır). Yayınlanan tüm web modelleri (`web/events/*/*.onnx`, her biri `< 1.8 MB`) SHA-256 özetleriyle birlikte doğrudan repoda yer alır.

---

## Yayın & Katkı

- **Statik yayın (`web/`):** `web/` klasörü kök-dışı hiçbir referans barındırmaz; Cloudflare Pages’e doğrudan Git bağlantısıyla (`Build output directory: web`) veya elle `npx wrangler pages deploy web --project-name=wiki2 --branch=main` komutuyla dağıtılabilir.
- **Katkı:** Kurulum ve PR adımları için [CONTRIBUTING.md](CONTRIBUTING.md), yeni etkinlik ekleme sözleşmesi için [AGENTS.md](AGENTS.md) dosyalarına bakın.

---

## Lisans & Üçüncü Taraf Varlıklar

- Bu depodaki **özgün kaynak kodlar, dokümantasyon, testler, özel görseller** (`favicon.svg`, `bg-sanctuary.webp`) ve **eğitilmiş ONNX modelleri** (`web/events/*/*.onnx`) [MIT Lisansı](LICENSE) ile lisanslanmıştır.
- `web/shared/assets/wiki/` altındaki **62 adet Metin2 oyun/wiki görseli** **MIT lisansı kapsamı dışındadır**; ilgili görsel ve marka hakları **Webzen Inc. / Gameforge 4D GmbH**’ye aittir. Ayrıntılar için [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) dosyasına bakın.
