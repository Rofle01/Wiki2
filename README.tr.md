# Wiki2 — Metin2 Etkinlik Çözücüleri

[English](README.md) | **Türkçe**

[![CI](https://github.com/Rofle01/Wiki2/actions/workflows/ci.yml/badge.svg)](https://github.com/Rofle01/Wiki2/actions/workflows/ci.yml)
[![License: MIT (Kod & Modeller)](https://img.shields.io/badge/License-MIT%20(Kod%20%26%20Modeller)-blue.svg)](LICENSE)
[![Canlı Demo](https://img.shields.io/badge/Canl%C4%B1%20Demo-Uygulamay%C4%B1%20A%C3%A7-ef4444.svg)](https://yabby-2uh.pages.dev)

Metin2'deki 6 mini oyun için tarayıcıda çalışan hamle öneri araçları. Tüm hesaplamalar WebAssembly ve Web Worker ile doğrudan kendi tarayıcınızda yapılır, sunucuya veri gitmez. Uygulama oyun istemcisine bağlanmaz, bellek okumaz ve otomatik tıklama yapmaz.

[Canlı Demoyu Aç](https://yabby-2uh.pages.dev) · [Algoritmalar ve Benchmarklar](docs/ALGORITHMS_AND_BENCHMARKS.md) · [Denetim Günlüğü](docs/AUDIT_LOG.md) · [Değişiklik Günlüğü](CHANGELOG.md)

<p align="center">
  <img src="docs/screenshots/home.png" alt="Wiki2 ana sayfa" width="49%" />
  <img src="docs/screenshots/solver-balik.png" alt="Balık Yapbozu canlı çözücü" width="49%" />
</p>

## Motorlar ve Sonuçlar

Kesin çözücüler hiç öğrenilmiş ağırlık kullanmadan doğrudan hesap yapar. Durum uzayı büyük olan oyunlarda ise GPU ile hesaplanan değer tabloları 1.8 MB altı ONNX modellerine sıkıştırılıp son oyun aramasıyla birleştirilir.

| Etkinlik | Motor | Yöntem | Ana Sonuç | Boyut |
| :--- | :--- | :--- | :--- | :--- |
| Balık Yapbozu (`balik`) | `YABBY` | Exact DP + ConvResNet ONNX | Ort. 15.69 hamle, %18.45 Altın | 681.8 KB |
| İmparatorluk Okeyi (`okey`) | `YANCI` | ConvNet ONNX + Son Oyun DP + Expectimax | %78.55 Gümüş+, %12.60 Altın | 1.74 MB |
| Kralı Yakala (`krali-yakala`) | `YARGI` | Exact Bayes + Knapsack DP + Rollout | %47.05 Altın, 525.6 ort. puan | Saf JS |
| Kâhin Yarışması (`kahin`) | `KÂHİN` | Exact Bayes + Expectimax + Açılış Tablosu | %61.61 galibiyet (NPC başlarken) | Saf JS |
| Yutnori (`yutnori`) | `YAZGI` | Katmanlı Bellman MDP + MLP ONNX | %79.35 Gümüş+, %35.78 Altın | 1.70 MB |
| Canavar Üçlüsü (`canavar-uclusu`) | `YANKI` | Exact Canonical Bellman DP | %85.21 Altın, %100 Gümüş+ | Saf JS |

<p align="center">
  <img src="docs/charts/benchmark_comparison.svg" alt="6 motorun hızlı benchmark özeti" width="100%" />
</p>

Matematiksel detaylar, güven aralıkları, ONNX SHA-256 özetleri ve tam tablolar [docs/ALGORITHMS_AND_BENCHMARKS.md](docs/ALGORITHMS_AND_BENCHMARKS.md) dosyasında yer alır.

## Kullanım

[Canlı Demoyu](https://yabby-2uh.pages.dev) masaüstü veya mobil tarayıcıda açabilirsiniz. Her çözücüde oyun yanına açılan Çözücü Modu ve pratik için Oyun Modu bulunur.

- `balik`: Saatlik sandık verimi için `Farm`, tek tahta için `EV` seçin.
- `okey`: Hızlı turlar için `Hızlı`, kritik eller için `Derin Analiz` kullanın.
- `krali-yakala`: Seri oyun için `Hızlı`, yüksek puanlı turlarda `Derin Analiz` açın.
- `kahin`: `Maks. Jeton` veya `Hedef Jeton` (`K=4..12`) hedefi seçin.
- `yutnori`: `Altın` (220+) veya `Gümüş` (150+) seçin; zar ve taş hamlesini birlikte gösterir.
- `canavar-uclusu`: `Altın` (`<=16` tur) veya `Min Tur` seçip açılan kartları `1-9` tuşlarıyla girin.

## Yerel Kurulum ve Testler

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Testleri çalıştırmak ve siteyi yerelde açmak için:

```bash
python scripts/validate_site.py
pytest -q
ruff check engines scripts tests
python scripts/run_benchmarks.py --mode quick
python scripts/serve_local.py
```

Ana klasörler: `engines/` (Python motorları), `web/` (statik web sitesi), `scripts/` (benchmark ve doğrulama araçları), `tests/` (birim ve JS-Python eşitlik testleri), `benchmarks/` (kayıtlı özet JSON), `docs/` (teknik notlar ve grafikler).

## Katkı ve Lisans

PR kuralları için [CONTRIBUTING.md](CONTRIBUTING.md), yeni etkinlik ekleme kuralları için [AGENTS.md](AGENTS.md) dosyasına bakın.

Kaynak kodlar, dokümanlar, özgün görseller ve ONNX modelleri [MIT Lisansı](LICENSE) kapsamındadır. `web/shared/assets/wiki/` altındaki 62 Metin2 oyun görseli bu lisansın dışındadır; hakları Webzen Inc. / Gameforge 4D GmbH'ye aittir ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
