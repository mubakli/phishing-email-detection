# Canlı demo senaryosu (≈ 2–3 dakika)

Başlat: `source .venv/bin/activate && python app/app.py` → tarayıcıda http://127.0.0.1:7860.
Modellerin yüklenmesi ~5 sn, her analiz < 0,5 sn. Sunumdan önce bir kez açıp bir örnek çalıştırın (ilk analiz biraz yavaş olabilir).

| # | Ne yapılır | Beklenen sonuç (test edildi) | Ne söylenir |
|---|---|---|---|
| 1 | "Hazır örnekler" → **PayPal account suspended** (Nazario) → Analiz et | 3 model PHISHING, olasılık ≈ 1 | Her model kendi doğrulama eşiğiyle karar veriyor. |
| 2 | Aşağıda **BiLSTM dikkat ağırlıkları** ve **TF-IDF kelime katkıları** | account / limited / update koyu; TF-IDF'te en çok katkı veren 10 kelime | Model neye bakıyor? Attention göreli, TF-IDF katkısı doğrusal. |
| 3 | Hazır örneklerden bir **Enron** e-postası | 3 model MEŞRU, olasılık ≈ 0 | |
| 4 | Aşağıdaki **spam** metnini yapıştır | 3 model MEŞRU (0,03 / 0,00 / 0,01) | Spam ≠ phishing; reklam spam'ini phishing saymıyor. |
| 5 | Aşağıdaki **Türkçe phishing** metnini yapıştır | **Sadece DistilBERT PHISHING (0,97)**; TF-IDF 0,17, BiLSTM 0,23 | Eğitimde hiç Türkçe yok. Ön-eğitimli model görülmemiş dağılımda daha iyi — kaynaklar arası testteki bulgunun canlı hâli. |
| 6 | (İsteğe bağlı) seyircinin yazdığı kısa bir e-posta | — | |

**4 · Spam**
- Konu: `Luxury replica watches 80% off`
- Metin: `Get the finest Swiss replica watches at unbeatable prices. Rolex, Omega, Tag Heuer. Free shipping worldwide. Visit our store today!`

**5 · Türkçe phishing**
- Konu: `Hesabınız askıya alındı`
- Metin: `Sayın müşterimiz, hesabınızda olağandışı bir giriş tespit edildi. Hesabınızın kapatılmaması için 24 saat içinde aşağıdaki bağlantıya tıklayarak şifrenizi doğrulayın.`

**Yedek İngilizce phishing (3 model PHISHING)**
- Konu: `Action required: unusual sign-in activity`
- Metin: `Dear customer, we detected an unusual sign-in attempt on your account. Your account will be suspended within 24 hours unless you verify your identity. Click the link below to confirm your password and billing details. Thank you, Security Team`

**Yedek meşru (3 model MEŞRU)**
- Konu: `Meeting notes for Thursday`
- Metin: `Hi team, attached are the notes from our project meeting. Please review the action items and let me know if I missed anything before Thursday. Thanks, Kerem`

Not: Genel spam'de DistilBERT'in yanlış alarm oranı test örnekleminde %16,6 (hesap/para temalı spam). Basit reklam spam'inde sorun yok; soru gelirse Q&A Z10.
