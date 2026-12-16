# AGENTS.md — Wiki2 // 倚天2 Mimari Anayasası

Bu belge, `Wiki2` (Metin2 Etkinlik Karar Motorları) deposunda çalışan tüm yapay zekâ kodlama ajanları ve geliştiriciler için bağlayıcı mimari kuralları, sözleşmeleri ve yeni etkinlik ekleme prosedürünü tanımlar.

---

## 1. Proje Özeti & Altın İlkeler

- **%100 Statik, İstemci-Taraflı Mimari:** Proje doğrudan Cloudflare Pages'a yüklenen saf statik bir web uygulamasıdır. Backend, API sunucusu veya Cloudflare Worker kullanılmaz; tüm ONNX/DP/Bayes çıkarımı kullanıcının tarayıcısında çalışır.
- **Tek Yayın Kökü (`web/`):** Cloudflare Pages (`wiki2` projesi) için yalnızca `web/` klasörü dağıtılır (doğrudan sürükle-bırak veya `wrangler pages deploy web`). `web/` kendi kendine tamamen yeterlidir (kök-dışı hiçbir referans barındırmaz).
- **Tek Gerçek Kaynak (`web/shared/events.js`):** Vitrin 3D Relic kartı, `#models` aktif çözücü kartları ve tüm çözücülerin `.hub-switch` üst menüsü `window.NEXUS_EVENTS` manifestinden dinamik üretilir. Yeni etkinlik eklerken eski etkinlik sayfalarına dokunulmaz. `window.NEXUS_ROADMAP` manifesti şimdilik boş (`[]`) tutulur; ana sayfada `#models-grid` altında `#next-solver-stage` kinetik vitrini (`Wiki2 ↔ Metin2`) gösterilir.
- **Eşit Derinlik Kuralı:** Her etkinlik istisnasız `web/events/<slug>/index.html` konumunda yaşar. Böylece her çözücü ortak dosyaları birebir aynı göreceli yoldan (`../../shared/*`) çeker.
- **Ortak Simya Görsel Dili:** 7 Ejderha Simya taşı teması (`yakut`, `grena`, `yesim`, `safir`, `ametist`, `elmas`, `oniks` — `<html data-theme="...">`), arka plan kanvası, ses sentezi, buzlu cam dropdown'lar ve efektler `web/shared/solver-theme.css` + `web/shared/solver-theme.js` tarafından sağlanır.
- **Klasik `<script>` Uyumluluğu:** `web/shared/*.js` dosyaları ES Module (`type="module"`) değil, klasik IIFE + `window.*` global yapısındadır.

---

## 2. Klasör Sahipliği & İzolasyon Kuralları

```text
Wiki2/
├── AGENTS.md                   # Mimari anayasa & yeni event playbook'u
├── engines/<slug>/             # 1 bağımsız Python klasörü = 1 etkinlik motoru
├── web/                        # TEK Cloudflare Pages yayın kökü
│   ├── index.html              # Ana vitrin (events.js'ten beslenir)
│   ├── _headers                # UTF-8 BOM'suz, COEP/COOP YOK; /events/:slug/*.onnx kuralı
│   ├── shared/                 # events.js, hub.*, solver-theme.*, favicon.svg, assets/
│   └── events/<slug>/          # index.html (+ varsa <model>.onnx)
├── scripts/                    # serve_local.py, validate_site.py
├── tests/                      # test_<slug>.py + test_site_integrity.py
├── artifacts/<slug>/           # Eğitim checkpoint'leri (.pth), ara .onnx ve benchmark JSON'ları
└── _archive/                   # Eski sürümler ve yedekler
```

### Kesin Yasaklar
1. **Çapraz İzolasyon:** Bir etkinlik üzerinde çalışırken **diğer etkinliklerin `engines/` veya `web/events/` dosyalarına KESİNLİKLE dokunma**.
2. **Kalıcı Silme Yasağı:** Hiçbir dosyayı kalıcı silme (`rm` / `del` yasak). Eski veya taşınan dosyaları `_archive/` altına uygun bir alt klasörle taşı.
3. **Temiz Yayın Kökü (`web/`):**
   - `web/` içine `.py` dosyası koyma.
   - `web/` dosyalarında `localhost`, `127.0.0.1` veya kök-dışı yol (`../nexus/`, `../../nexus/`, `../web/`) bırakma.
   - `web/_headers` UTF-8 **BOM'suz** olmalı ve kesinlikle `Cross-Origin-Embedder-Policy` (`COEP`) / `Cross-Origin-Opener-Policy` (`COOP`) içermemelidir (aksi hâlde CDN script/font yüklemeleri bozulur).

---

## 3. Çözücü Sayfası DOM & JS Sözleşmesi (Solver Contract)

Her `web/events/<slug>/index.html` dosyası aşağıdaki sözleşmeye uymak zorundadır:

### Zorunlu HTML İskeleti
- `<link rel="icon" type="image/svg+xml" href="../../shared/favicon.svg" />`
- `<link rel="stylesheet" href="../../shared/solver-theme.css" />`
- `<body data-event="<slug>">`
- `<canvas id="ambientCanvas"></canvas>`
- Üst bar & iki sütunlu yerleşim:
  - `.app > .topbar > (.logo-group > .hub-switch) + .nav-right > .tabs`
  - `.layout > .card + aside.card` (veya iki `.card`)
- `</body>` kapanışından hemen önce (sıra önemlidir):
  ```html
  <script src="../../shared/events.js"></script>
  <script src="../../shared/solver-theme.js"></script>
  ```

### Canvas, Tema & Uzantı API Kuralları
- **Inline `#ambientCanvas` animasyon döngüsü YAZMA.** Arka plan partikül/aurora kanvasını tek ve `visibilitychange` duraklatmalı döngüde `solver-theme.js` yönetir.
- Yeni etkinliklerde `solver-theme.js` içine oyun-özel `MutationObserver` hack'i eklemek yerine `window.NexusTheme` genel API'sini kullan:
  - `window.NexusTheme.getEvent()` → aktif event manifest objesi
  - `window.NexusTheme.sharedBase` / `window.NexusTheme.siteRoot` → çözümlenmiş temel URL'ler
  - `window.NexusTheme.sfx(name)` → `'click' | 'flip' | 'apply' | 'tick' | 'celebrate'`
  - `window.NexusTheme.shootBeam(containerEl, color)` → ışık taraması efekti
  - `window.NexusTheme.celebrate(containerEl)` → zafer parıltısı + ışık taraması + ses
  - `window.NexusTheme.setGuide(title, rows)` → sol alt `.nexus-solver-guide` kısayol kartı (`rows: [{ label, keys }]` veya `[[label, keys]]`; gizlemek için `setGuide(null, null)`)

### Motor & Senkron Kuralları
- **ONNX Motorları (`engineType: 'onnx'`):**
  - Model dosyası aynı klasörde `./<model>.onnx` olarak yaşar (`web/_headers` içindeki `/events/:slug/*.onnx` kuralı tüm gelecek modelleri otomatik önbellekler; Cloudflare Pages tek `*` splat desteklediği için `:slug` placeholder kullanılır).
  - Oturum açılmadan önce mutlaka şu iki ayar yapılmalıdır:
    ```javascript
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    ```
- **Saf JS / Ağırlık Tabanlı Motorlar (`engineType: 'js-inline'`):**
  - Python tarafındaki optimize edilmiş JSON ağırlıkları ile HTML içindeki JS ağırlık objesi **1:1 birebir senkron** tutulmalıdır.
  - Yeni bir ağırlıklı saf-JS motoru eklendiğinde bu 1:1 senkron denetimi `scripts/validate_site.py` ve `tests/test_site_integrity.py` içine de eklenmelidir.

---

## 4. Yeni Metin2 Etkinliği Ekleme Checklist'i (6 Adım)

1. **Python Motoru:** `engines/<slug>/` altında oyun kurallarını (`rules.py`), çözücüyü (`solver.py` / DP / Bayes / RL) ve benchmark scriptini yaz.
2. **Birim & Matematik Testleri:** `tests/test_<slug>.py` dosyasını ekle; kural doğruluğu, simetri/olasılık ve çözücü kalite testlerini geçir.
3. **Model & Çıktı Yerleşimi:** Varsa nihai `.onnx` dosyasını `web/events/<slug>/<model>.onnx` konumuna yerleştir (ara `.pth` checkpoint'leri, ara `.onnx` dosyaları ve benchmark JSON'ları `artifacts/<slug>/` altında kalır).
4. **Çözücü Arayüzü:** `web/events/<slug>/index.html` sayfasını Bölüm 3'teki Solver Contract'a uygun oluştur (`<body data-event="<slug>">`, `../../shared/*`, `window.NexusTheme` API).
5. **Tek Nokta Kaydı:** Gerekli resmi ikon/görselleri `web/shared/assets/wiki/` altına ekle ve `web/shared/events.js` içindeki `window.NEXUS_EVENTS` dizisine **tek 1 obje** ekle. Vitrin 3D kartı, `#models` grid'i ve tüm çözücülerin `.hub-switch` üst menüleri otomatik güncellenir. (Eğer etkinlik daha önce `window.NEXUS_ROADMAP` içindeyse oradan çıkarılıp `AGENTS.md` ve `README.md` yol haritası tabloları güncellenir.)
6. **Doğrulama & Canlı QA:** `pytest -q`, `scripts/validate_site.py` ve `scripts/serve_local.py` üzerinden canlı tarayıcı kontrolünü (0 konsol hatası, 0 404) tamamla.

---

## 5. Zorunlu Çıkış Kapısı (Definition of Done)

Bir görev ancak aşağıdaki kapıların tamamı temiz geçildiğinde tamamlanmış sayılır (sanal ortam etkinleştirildikten sonra: Linux/macOS `source .venv/bin/activate`, Windows `.\venv\Scripts\Activate.ps1`):

1. **Linter (Ruff):**
   ```bash
   ruff check engines scripts tests
   ```
   → `0 hata` (exit code `0`)
2. **Test Paketi (Birim + Site Bütünlüğü + Node.js ↔ Python Parite):**
   ```bash
   pytest -q
   ```
   → %100 PASSED (tüm etkinlik testleri + `tests/test_site_integrity.py` + `tests/test_js_python_parity.py`)
3. **Statik Site & Senkron Doğrulayıcı:**
   ```bash
   python scripts/validate_site.py
   ```
   → `0 hata` (exit code `0`)
4. **Canlı Tarayıcı QA:**
   ```bash
   python scripts/serve_local.py --no-browser
   ```
   → `/` ve etkilenen `/events/<slug>/` sayfalarında **0 konsol hatası**, **0 HTTP 404**.

---

## 6. Mevcut Etkinlik Envanteri

| Slug | Etkinlik | Bot Kimliği | Motor Tipi | Web Sayfası | Model / Ağırlık Kaynağı | Python Motoru | Test Dosyası |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `balik` | Balık Yapbozu | `YABBY` | `onnx` | `web/events/balik/index.html` | `web/events/balik/yabby.onnx` | `engines/balik/` | `tests/test_v3.py` |
| `okey` | İmparatorluk Okeyi | `YANCI` | `onnx` | `web/events/okey/index.html` | `web/events/okey/yabby_okey.onnx` + `okey.worker.js` | `engines/okey/` | `tests/test_okey.py` |
| `krali-yakala` | Kralı Yakala | `YARGI` | `js-inline` | `web/events/krali-yakala/index.html` | `engines/krali_yakala/best_weights.json` (1:1 JS `WEIGHTS`) + `engine.js` + `krali-yakala.worker.js` | `engines/krali_yakala/` | `tests/test_krali_yakala.py` |
| `kahin` | Kâhin Yarışması | `KÂHİN` | `js-inline` | `web/events/kahin/index.html` | `web/events/kahin/engine.js` + `opening_table.json` + `kahin.worker.js` | `engines/kahin/` | `tests/test_kahin.py` |
| `yutnori` | Yutnori | `YAZGI` | `onnx` | `web/events/yutnori/index.html` | `web/events/yutnori/yabby_yutnori.onnx` + `engine.js` (`prob_config.json` 1:1) | `engines/yutnori/` | `tests/test_yutnori.py` |
| `canavar-uclusu` | Canavar Üçlüsü | `YANKI` | `js-inline` | `web/events/canavar-uclusu/index.html` | `web/events/canavar-uclusu/engine.js` | `engines/canavar_uclusu/` | `tests/test_canavar_uclusu.py` |

---

## 7. Sonraki Çözüm Vitrini & Yol Haritası Sözleşmesi (`#next-solver-stage` / `NEXUS_ROADMAP`)

Aktif 6 çözücü (`Balık Yapbozu`, `İmparatorluk Okeyi`, `Kralı Yakala`, `Kâhin Yarışması`, `Yutnori`, `Canavar Üçlüsü`) dışında geliştirme sürecindeki sonraki çözümler ana sayfada tek ve sade bir vitrin bloğuyla temsil edilir.

### Ana Sayfa Kinetik Vitrin Sözleşmesi (`web/index.html`, `web/shared/hub.css`, `web/shared/hub.js`)
- **Konum:** Ana sayfadaki `#models` bölümünün en altında, aktif model kartlarının (`#models-grid`) hemen altında `#next-solver-stage` bloğu yer alır.
- **İçerik & Hareket:** `#next-solver-word` üzerinde GPU hızlandırmalı `Wiki2 ↔ Metin2` kinetik tipografi geçişi ve altında `"Sonraki çözüm yükleniyor..."` durum satırı bulunur.
- **Görsel Dil:** Sabit (hardcoded) tema rengi içermez; tüm aura, kenar çizgisi, vurgu ve `"2"` rengi aktif Ejderha Simya taşı CSS token'larından (`--accent-primary`, `--accent-tertiary`, `--bg-surface`, `--bg-void`) dinamik olarak türetilir.
- **Tıklanabilir Etkileşim (0 adet 404):** `#next-solver-stage` erişilebilir etkileşimli bir bileşendir (`role="button"`, `tabindex="0"`). Henüz olmayan bir `/events/...` adresine **asla yönlendirme yapmaz**; tıklandığında veya `Enter`/`Space` ile tetiklendiğinde `AudioEngine.click()` sesiyle `Wiki2 ↔ Metin2` geçişini oynatır. `events.js` içindeki `DEFAULT_BLOCKED_SELECTOR` listesinde yer aldığı için arka plan sprite tıklamalarıyla çakışmaz.
- **Performans & Erişilebilirlik:** `IntersectionObserver` ve `visibilitychange` ile görünür değilken zamanlayıcıları durdurur, `prefers-reduced-motion: reduce` altında hareketi devre dışı bırakır.

### Veri & İzolasyon Sözleşmesi (`web/shared/events.js`)
- **`window.NEXUS_EVENTS` İzolasyonu:** `window.NEXUS_EVENTS` dizisine **KESİNLİKLE** henüz sayfası olmayan (`upcoming`) kayıt ekleme. Aksi hâlde 3D Relic, çözücü `.hub-switch` üst menüleri ve `scripts/validate_site.py` kırılır.
- **`window.NEXUS_ROADMAP`:** Şu an boş dizi (`window.NEXUS_ROADMAP = []`) olarak korunur (`tests/test_site_integrity.py` tarafından doğrulanır). İleride açık yol haritası öğeleri eklenirse her kayıt `order`, `slug`, `name`, `badge`, `shortDesc`, `detailText`, `status: 'upcoming'` alanlarını taşımalı, `window.NEXUS_EVENTS` ile çakışmamalı ve `scripts/validate_site.py` denetiminden geçmelidir.
- **Çapraz İzolasyon:** Vitrin/roadmap öğeleri 3D Relic vitrinine veya `web/events/*` çözücü sayfalarının `.hub-switch` üst barına eklenmez; mevcut çözücü HTML'lerine dokunulmaz.
- **Canlıya Terfi:** Yeni bir etkinliğin motoru ve çözücü arayüzü tamamlandığında Bölüm 4'teki 6 adımlı prosedürle `window.NEXUS_EVENTS`'e eklenir ve hem `AGENTS.md` hem `README.md` güncellenir.
