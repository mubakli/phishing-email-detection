# Phishing E-posta Tespiti — Model Phishing'i mi Öğreniyor, Veri Setini mi?

🇬🇧 [English version / İngilizce sürüm](README.md)

Derin Öğrenme dersi dönem projesi. **TR:** E-posta metninden phishing/dolandırıcılık tespiti; klasik
TF-IDF+LR, sıfırdan eğitilen BiLSTM+Attention ve ince ayarlı DistilBERT karşılaştırması, kaynaklar arası
genelleme analizi ve canlı Gradio demosu.

**Görev.** E-postaların ikili sınıflandırması: `1 = phishing / dolandırıcılık`, `0 = meşru`.
**Temel nokta.** Popüler Kaggle phishing veri seti, _genel spam_ ile phishing'i birbirine karıştırıyor ve
her phishing e-postasını meşru e-postalardan farklı korpuslardan alıyor. Biz (1) spam ile phishing'i ayırıyoruz,
(2) korpus kaynaklı yapay izleri ve yakın-kopya sızıntısını temizliyoruz ve (3) phishing _kaynağı_ değiştiğinde
modellerin hâlâ çalışıp çalışmadığını test ediyoruz (kaynaklar arası değerlendirme).

| Model                                              | Tür                | Eğitim ortamı |
| -------------------------------------------------- | ------------------ | ------------- |
| TF-IDF (1–2 gram) + Lojistik Regresyon             | klasik baseline    | yerel CPU     |
| BiLSTM + toplamsal attention (sıfırdan)            | RNN                | Colab T4      |
| DistilBERT (`distilbert-base-uncased`, ince ayarlı) | Transformer        | Colab T4      |

Sonuçlar: [`results/summary.md`](results/summary.md) · hata analizi: [`results/error_analysis.md`](results/error_analysis.md) ·
rapor: [`reports/technical_report.md`](reports/technical_report.md) · veri: [`DATASET_CARD.md`](DATASET_CARD.md) ·
literatür: [`reports/literature.md`](reports/literature.md)

## Depo yapısı

```
configs/      data.yaml + her deney için bir YAML (ana ve kaynaklar arası çalıştırmalar)
src/          preprocess.py (ortak temizleme), evaluate.py, training.py, inference.py, models/
scripts/      prepare_data.py, leakage_probe.py, train_*.py, run_experiments.py, make_summary.py,
              make_data_figures.py, make_result_figures.py, error_analysis.py
notebooks/    colab_train.ipynb (BiLSTM + DistilBERT'in GPU ile eğitimi)
app/          Gradio demosu (app.py), demo örnekleri
data/         splits/ ve reports/ commit edilir; raw/ ve processed/ üretilir (gitignore'da)
results/      her çalıştırma için metrikler, tahminler, grafikler; summary.md; figures/
reports/      literature.md, technical_report.md
slides/       sunum
```

## Yeniden üretme

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. veri: Kaggle veri setini indirir (hesap gerekmez), temizler, tekilleştirir, böler
python scripts/prepare_data.py            # -> data/processed/*.parquet, data/splits/*_ids.txt, data/reports/
python scripts/leakage_probe.py           # -> data/reports/leakage_probe.md
python scripts/make_data_figures.py

# 2. klasik baseline (CPU, birkaç dakika)
python scripts/run_experiments.py --models tfidf_lr

# 3. sinir ağı modelleri: notebooks/colab_train.ipynb dosyasını Colab'da (T4 GPU) açıp "Run all" çalıştırın
#    (veya GPU'lu yerel makinede: pip install torch transformers && python scripts/run_experiments.py --models bilstm distilbert)
#    ardından dışa aktarılan phishing_training.zip dosyasını deponun kök dizinine açın.

# 4. tablolar, grafikler, hata analizi
python scripts/make_summary.py
python scripts/make_result_figures.py
python scripts/error_analysis.py

# 5. demo (yalnızca yerel, http://127.0.0.1:7860)
python app/app.py
```

`prepare_data.py` deterministiktir: Colab not defteri bölmeleri yeniden üretir ve bunların commit edilmiş
`data/splits/*_ids.txt` dosyalarıyla aynı olduğunu doğrular; böylece her model aynı satırlarla eğitilir ve test edilir.
Model ağırlıkları (boyut nedeniyle) commit edilmez; yukarıdaki komutlarla üretilir.

### Demoyu eğitilmiş modellerle çalıştırma (eğitim gerekmez)

Eğitilmiş ağırlıklar release varlıkları olarak yayımlanmıştır
([v1.0](https://github.com/mubakli/phishing-email-detection/releases/tag/v1.0)); indirirken sağlama toplamları doğrulanır:

```bash
pip install -r requirements.txt torch transformers   # torch/transformers yalnızca BiLSTM + DistilBERT için gerekli
python scripts/download_models.py                    # -> models/tfidf_lr, models/bilstm, models/distilbert
python app/app.py                                    # http://127.0.0.1:7860
```

Özel (private) bir depo için betik GitHub CLI'a (`gh auth login`) geri düşer. Demo bulduğu her modeli yükler;
`torch` yoksa yalnızca TF-IDF + LR ile çalışır.

## Ana sonuçlar (test seti)

| Model              | Precision | Recall |    F1 | PR-AUC | Recall, Nazario→Nigerian | Phishing diye işaretlenen spam |
| ------------------ | --------: | -----: | ----: | -----: | -----------------------: | -----------------------------: |
| TF-IDF + LR        |     0.993 |  0.979 | 0.986 |  0.997 |                     0.03 |                          4,8 % |
| BiLSTM + Attention |     0.996 |  0.951 | 0.973 |  0.995 |                     0.01 |                          7,9 % |
| DistilBERT         |     0.989 |  0.985 | 0.987 |  0.998 |                     0.22 |                         16,6 % |

Tüm modeller aynı dağılımda neredeyse mükemmeldir, ancak phishing kaynağı değiştiğinde recall çöker;
önceden eğitilmiş DistilBERT en iyi genellemeyi yapar fakat aynı zamanda en çok genel spam'i işaretler. Ayrıntılar:
[`reports/technical_report.md`](reports/technical_report.md).

## Yöntem — tek paragrafta

Altı açık korpus (Nazario, Nigerian fraud, Enron, Ling-Spam, CEAS-2008, SpamAssassin) →
etiket eşleme (genel spam hariç tutulur) → birleşik normalizasyon (`src/preprocess.py`) → birebir ve MinHash
ile yakın-kopya çıkarma/gruplama → kaynağa göre katmanlandırılmış 70/15/15 gruplu bölme. Her model doğrulama
PR-AUC'sine göre seçilir; karar eşiği doğrulama kümesinde (maks. F1) belirlenir ve test setine dokunulmadan önce
dondurulur. Metrikler: precision, recall, F1, ROC-AUC, **PR-AUC** (sınıf oranı ≈ 1:8), karışıklık matrisi.

## Güvenlik

Demo hiçbir zaman e-posta HTML'ini render etmez, ekleri açmaz ve URL'leri getirmez (URL'ler
`hxxp://example[.]com` biçiminde etkisizleştirilmiş olarak gösterilir). Yalnızca `127.0.0.1` adresine bağlanır.
Demo örnekleri herkese açık test bölmesinden alınır ve adresler `user@example.com` ile değiştirilmiştir.
