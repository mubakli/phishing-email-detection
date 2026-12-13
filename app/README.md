# E-posta kimlik avı demosu

Proje kök dizininde çalıştırın.

```sh
python -m pip install -r requirements.txt
python app/app.py
```

Arayüz `http://127.0.0.1:7860` adresinde açılır. Bir örnek seçin, konu ve metin girin veya en fazla 2 MB boyutunda bir `.eml` dosyası yükleyin. Dosya yüklendiğinde analizde dosyanın konusu ve metni kullanılır. Ekler dosya adı ve MIME türüyle listelenir.

Demo, `models/<run_name>/` içindeki model dosyalarını ve `results/<run_name>/threshold.json` içindeki doğrulama eşiğini kullanır. Yerelde TF-IDF + LR modelini hazırlamak için `python scripts/train_tfidf_lr.py --config configs/tfidf_lr.yaml` komutunu çalıştırın. BiLSTM için PyTorch, DistilBERT için PyTorch ve Transformers gerekir. Hazır modellerin dosyalarını ilgili dizinlere kopyaladıktan sonra uygulamayı yeniden başlatın.

Google Colab'da `python app/app.py --share` komutu herkese açık bir paylaşım bağlantısı oluşturur.

`python app/make_examples.py` hazır örnekleri yeniden oluşturur. Yedi örnek TEST bölümünden, genel spam örneği ise `spam_holdout.parquet` dosyasından gelir ve JSON'da etiketi `null` olarak saklanır. E-posta adresleri `user@example.com`, özgün bağlantılar `https://example.com/` ile değiştirilir.
