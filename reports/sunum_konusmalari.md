# Sunum konuşma metni — 3 kişi

Toplam süre ≈ 13–14 dakika + sorular. Metinler ezberlemek için değil, ne söyleneceğini netleştirmek için;
kendi cümlelerinizle söyleyin. **Kalın** yerler mutlaka geçmesi gereken sayılar/mesajlar.

| Kişi | Slaytlar | Konu | Süre |
|---|---|---|---|
| **Muhammet Burak ASARCIKLI** | 1 · 2 · 3 · 4 | Problem, veri seti, ilgili çalışmalar | ≈ 4,5 dk |
| **Kerem Yılmaz** | 5 · 6 · 7 · 8 | Modeller, eğitim, sonuçlar, hata analizi | ≈ 5 dk |
| **Salih Kerim Aslan** | 9 · 10 | Canlı demo, sonuç, soruları karşılama | ≈ 4 dk |

Hazırlık: Salih sunumdan önce demoyu açık bıraksın (`source .venv/bin/activate && python app/app.py`,
tarayıcıda http://127.0.0.1:7860) ve bir kez "Analiz et"e bassın — ilk analiz biraz yavaş olabiliyor.
Demo metinleri: `app/demo_script.md`. Olası sorular: `reports/qa_hazirlik.md`.

---

## Muhammet Burak ASARCIKLI — Slayt 1–4

### Slayt 1 · Phishing E-posta Tespiti (≈ 1 dk)
> Merhaba, ben Muhammet Burak Asarcıklı. Ekibimde Kerem Yılmaz ve Salih Kerim Aslan var. Ben veri hazırlama ve
> sızıntı analizini, Kerem model eğitimi ve deneyleri, Salih de demo ve dokümantasyonu üstlendi.
>
> Projemizin konusu phishing e-posta tespiti. Phishing, kullanıcıyı kandırarak parolasını, kart bilgisini ya da
> parasını almaya çalışan e-postalar. Sağdaki rakamlar sorunun büyüklüğünü gösteriyor: FBI'ın 2024 raporunda
> phishing **en sık şikâyet edilen suç türü**, e-posta tabanlı dolandırıcılık kaybı **2,77 milyar dolar**.
>
> Görevimiz: e-postanın konu ve metnine bakarak phishing mi, meşru mu olduğunu tahmin etmek. Ama asıl
> sorumuz başlıkta: literatürde bu iş için %99 başarı raporlanıyor. **Model gerçekten phishing'i mi öğreniyor,
> yoksa veri setinin kendisini mi?**

### Slayt 2 · Veri seti (≈ 1,5 dk)
> Kaggle'daki popüler "Phishing Email Dataset"i kullandık. Bu set aslında 6 farklı e-posta derleminin birleşimi.
> İncelerken önemli bir şey fark ettik: 4 derlemde "1" etiketi phishing değil, **sıradan reklam spam'i**.
> Spam ile phishing aynı şey değil; biri ürün satmaya, diğeri bilgi çalmaya çalışıyor.
>
> Bu yüzden etiketi yeniden tanımladık: sadece Nazario ve Nigerian dolandırıcılık derlemleri phishing,
> diğerlerinin meşru e-postaları meşru. **31 bin genel spam'i eğitimden çıkardık**, sadece analizde kullandık.
>
> Sonra metinleri temizledik: HTML'i metne çevirdik, linkleri, e-posta adreslerini ve sayıları ortak işaretlere
> dönüştürdük, derlemin adını ele veren kelimeleri maskeledik. **1.646 birebir kopyayı sildik** ve neredeyse
> aynı e-postaları MinHash ile grupladık, aynı grup hem eğitimde hem testte olmasın diye.
>
> Sonuçta **42.829 e-posta, 4.781 phishing, yani 1'e 8 dengesiz** bir veri seti. Bu dengesizlik yüzünden
> doğruluk yerine precision, recall, F1 ve PR-AUC raporluyoruz. Veriyi %70-15-15 böldük ve bölme dosyalarını
> GitHub'a koyduk; herkes aynı veriyle tekrar üretebilir.
>
> Eğitim bölümünde **29.978 e-posta** var, bunların **3.346’sı phishing veya dolandırıcılık**. Pozitif örnekler
> iki kaynaktan, meşru örnekler başka dört kaynaktan geliyor. Modelin kaynak ipuçlarını öğrenme riski burada başlıyor.

### Slayt 3 · Klasik yöntemler (≈ 1 dk)
> Literatürde klasik yöntemler dört grupta. Kara listeler bilinen kötü adresleri engelliyor; ucuz ama yeni
> saldırıyı kaçırıyor. Kural tabanlı filtreler, örneğin SpamAssassin, yorumlanabilir ama sürekli bakım istiyor.
> Elle özellik çıkarılan makine öğrenmesi yöntemleri %96 üzeri tespit sağlıyor ama başlık ve URL bilgisine bağımlı.
>
> Bizim için en önemlisi sonuncusu: **bu veri setini yayımlayan çalışma TF-IDF ve SVM ile %99,1 doğruluk
> raporluyor.** Biz de TF-IDF + lojistik regresyonu klasik referans modelimiz olarak kullandık.

### Slayt 4 · Derin öğrenme çalışmaları (≈ 1 dk)
> Derin öğrenme tarafında da skorlar çok yüksek: LSTM, attention'lı modeller, DistilBERT, hatta GPT-4 ile %98–99.
> Ama tablonun son sütununa bakınca ortak bir zayıflık görüyoruz: **veri değişince performans düşüyor.**
> Halgaš'ta veri birleşimi değişince, Jamal'de dengesiz veride, Toth'ta farklı veri setinde 40 puana kadar düşüş var.
>
> Bizim katkımız bu boşluğa yönelik: spam'i phishing'den ayırdık, kaynak sızıntısını ölçtük, kaynak değişince
> ne olduğunu test ettik ve üç farklı mimariyi tamamen aynı koşullarda karşılaştırdık.
>
> **Geçiş:** Bu modellerin ne olduğunu ve nasıl eğittiğimizi Kerem anlatacak.

---

## Kerem Yılmaz — Slayt 5–8

### Slayt 5 · Üç mimari (≈ 1,5 dk)
> Teşekkürler. Üç model karşılaştırdık; üçü de aynı temizlenmiş metni, aynı bölmeyi ve aynı karar kuralını kullanıyor.
>
> Birincisi **TF-IDF + lojistik regresyon**: kelimelerin ve kelime çiftlerinin ağırlığına bakan klasik referans.
> Hızlı ve yorumlanabilir ama kelime sırasını ve bağlamı görmüyor.
>
> İkincisi **BiLSTM + attention**, tamamen sıfırdan eğittik. E-posta sıralı bir metin; çift yönlü LSTM her kelimeyi
> hem öncesi hem sonrasıyla birlikte okuyor. Üstündeki attention katmanı hangi kelimelere daha çok baktığını
> gösteriyor, bunu demoda göreceksiniz.
>
> Üçüncüsü **DistilBERT**, önceden büyük metinlerle eğitilmiş bir Transformer; biz sadece ince ayar yaptık.
> Self-attention sayesinde "acil", "hesabınız kapanacak", "parolanızı girin" gibi metnin farklı yerlerindeki
> ipuçlarını birbirine bağlayabiliyor.
>
> Uzun e-postalarda metnin hem başını hem sonunu aldık, çünkü phishing'de link ve "hemen doğrulayın" gibi
> ifadeler genelde sonda oluyor.

### Slayt 6 · Eğitim süreci (≈ 1 dk)
> Sinir ağlarını Google Colab'da T4 GPU ile eğittik. BiLSTM'de Adam optimizer kullandık ve veri 1'e 8 dengesiz
> olduğu için phishing hatalarına **8 kat ağırlık** verdik. DistilBERT'te AdamW, küçük öğrenme oranı ve
> warmup kullandık; 3 epoch yetti.
>
> Sağdaki dört kural sonuçların güvenilirliği için önemli: tüm modeller **aynı bölmeyi** kullanıyor; en iyi epoch'u
> ve karar eşiğini **sadece doğrulama setinde** seçtik, test setine yalnızca bir kez, en sonda baktık.
> Burak'ın bahsettiği sızıntı kontrolünü yaptık ve bir de kaynaklar arası test tasarladık, birazdan göstereceğim.

### Slayt 7 · Aynı dağılımda sonuçlar (≈ 1 dk)
> Normal test setinde üç model de neredeyse kusursuz: **F1 ve PR-AUC 0,97–0,99 arası.** En iyi DistilBERT:
> 718 phishing'den sadece **11'ini kaçırıyor**. BiLSTM en temkinli model; en az yanlış alarmı veriyor ama
> 35 phishing kaçırıyor.
>
> Sağ alttaki eğrilerde BiLSTM'in 3. epoch'tan sonra ezberlemeye başladığını görüyoruz: eğitim kaybı düşerken
> doğrulama kaybı yükseliyor. Erken durdurma bunu yakaladı. DistilBERT ise kararlı.
>
> **DistilBERT’in F1 skoru %98,7, TF-IDF’in %98,6.** Bu kadar yakın iki skorun ne kadarı phishing bilgisi,
> ne kadarı veri kaynağına özgü ipuçları? Bunu görmek için bir sonraki deneyi yaptık.

### Slayt 8 · Kaynak değişince (≈ 1,5 dk)
> Bu deneyde bir phishing kaynağını eğitimden tamamen çıkardık. Örneğin modeli sadece Nazario phishing'iyle
> eğittik ve hiç görmediği Nigerian dolandırıcılık e-postalarıyla test ettik.
>
> Sonuç çarpıcı: %98 olan recall **%1 ile %25 arasına düşüyor.** Yani modeller "phishing"i değil, büyük ölçüde
> eğitimde gördükleri phishing türünü öğrenmiş. ROC-AUC'nin yüksek kalması da sıralamanın kısmen korunduğunu,
> sorunun önemli bir kısmının eşikte olduğunu gösteriyor.
>
> **DistilBERT’in yakalama oranı** Nazario’dan Nigerian’a geçince **%22,5**, ters yönde **%21,8** oldu.
> Sıralamayı ölçen PR-AUC’de iki yönde de öndeydi. Eğitimde kullanılmayan 3.000 sıradan spam örneğinin
> **%16,6’sını phishing olarak işaretledi**. TF-IDF’te bu oran %4,8.
>
> Hata analizinde bir şey daha bulduk: modellerin en emin şekilde "kaçırdığı" bazı phishing örnekleri aslında
> veri setindeki **etiket hataları**; mesela dolandırıcılık klasöründe kostüm alışverişiyle ilgili bir e-posta var.
>
> **Geçiş:** Şimdi Salih modelleri canlı olarak gösterecek.

---

## Salih Kerim Aslan — Slayt 9–10 + sorular

### Slayt 9 · Canlı demo (≈ 2,5–3 dk)
> Teşekkürler. Uygulamamız Gradio ile yazılmış bir web arayüzü. Konu ve metni yapıştırıyoruz, üç model de aynı
> anda olasılık ve karar veriyor. Güvenlik için e-postadaki HTML çalıştırılmıyor, ekler açılmıyor, linkler
> tıklanamaz hale getiriliyor ve uygulama sadece bu bilgisayarda çalışıyor.
>
> *(Slayttan uygulamaya geç. `app/demo_script.md` sırasını izle.)*
>
> 1. **PayPal örneği:** "Hazır örneklerden bir phishing e-postası seçiyorum… Üç model de PHISHING diyor.
>    Aşağıda BiLSTM'in en çok dikkat ettiği kelimeler koyu: account, limited, update."
> 2. **Enron örneği:** "Şimdi şirket içi normal bir e-posta… Üçü de MEŞRU."
> 3. **Spam (replika saat):** "Bu bir reklam spam'i. Üç model de MEŞRU diyor; spam'i phishing saymıyor,
>    çünkü veri setinde bu ayrımı biz yaptık."
> 4. **Türkçe phishing:** "Son olarak Türkçe bir phishing yazıyorum. Eğitim verisinde hiç Türkçe yok.
>    TF-IDF ve BiLSTM kaçırıyor, DistilBERT yakalıyor. **0,97 bu tek e-postanın model skoru.**
>    Türkçe performansını ölçmek için ayrı bir etiketli test setine ihtiyacımız var."
>
> *(Demo çalışmazsa: slayttaki ekran görüntüsü üzerinden anlat ya da yedek videoyu aç.)*

### Slayt 10 · Sonuç (≈ 1 dk)
> Sonuç olarak DistilBERT’in aynı kaynaklardan ayrılan testte F1 skoru **%98,7**. Eğitim dışında bırakılan
> phishing kaynağında ise yakalama oranı **yaklaşık %22**. Bu fark, gerçek kullanım öncesi hangi verileri
> toplamamız gerektiğini gösteriyor.
>
> **Önceliğimiz**, farklı ve güncel kaynaklardan doğrulanmış phishing ve meşru e-postalar toplamak.
> Eğitim verimiz İngilizce ve derlemlerin önemli bölümü eski. Türkçe için ayrı bir test seti hazırlamak,
> sıradan spam örneklerini değerlendirmeye katmak ve şüpheli etiketleri elle doğrulamak gerekiyor.
>
> Kod, veri kartı, teknik rapor ve eğitilmiş modeller GitHub'da. QR kodla ulaşabilirsiniz.
> Dinlediğiniz için teşekkürler, sorularınızı alabiliriz.

---

## Soru-cevapta kim cevaplar?

| Soru konusu | Cevaplayan | Hazır cevap (`reports/qa_hazirlik.md`) |
|---|---|---|
| Veri seti, etiket kararı, spam ayrımı, sızıntı, kopya temizliği, bölme | **Burak** | Z1–Z6 civarı veri soruları |
| Mimari seçimi, hiperparametreler, kayıp, aşırı öğrenme, eşik seçimi, sonuçlar | **Kerem** | Z7, Z9, Z10 |
| Demo, attention açıklaması, güvenlik, kod/tekrar üretilebilirlik, gelecek çalışma | **Salih** | Z8, Z11 |
| Hata analizi, etiket hataları | Burak veya Kerem | Z12 |

İpucu: Bir soru ikinci kişiye gidecekse "Bunu Kerem daha iyi anlatır" diyerek yönlendirmek yeterli.
