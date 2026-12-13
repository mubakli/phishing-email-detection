# Test hata analizi

## TF-IDF + LR

### Kaynağa göre test sonuçları

| Kaynak | Gerçek sınıf | Örnek | Phishing tahmini | Meşru tahmini | Ölçüt | Oran |
| --- | --- | --- | --- | --- | --- | --- |
| CEAS_08 | Meşru | 2568 | 2 | 2566 | Yanlış pozitif oranı | 0.08% |
| Enron | Meşru | 2169 | 2 | 2167 | Yanlış pozitif oranı | 0.09% |
| Ling | Meşru | 360 | 1 | 359 | Yanlış pozitif oranı | 0.28% |
| Nazario | Phishing | 229 | 218 | 11 | Duyarlılık | 95.20% |
| Nigerian_Fraud | Phishing | 489 | 485 | 4 | Duyarlılık | 99.18% |
| SpamAssasin | Meşru | 612 | 0 | 612 | Yanlış pozitif oranı | 0.00% |

### Yanlış negatifler · En emin 10 tahmin

| sample_id | Kaynak | Phishing olasılığı | text_clean (ilk 200 karakter) |
| --- | --- | --- | --- |
| 0c9f56d5dba7aee5 | Nigerian_Fraud | 0.000609 | re : &lt;name&gt; costumes no luck this weekend with light colored or brown sweats . we looked in the mall , target and kohl and only some dark colored sweats . there are lots of clothes in khaki colored -  |
| 2179a221ae698c50 | Nigerian_Fraud | 0.004812 | low relative humidity . the cream of the crop for 0 - get in early ! dsdi is set to rock your portfolio ! dsi direct sales , inc . symbol : dsdi price : $ 0 . 0 there is a massive promotion underway t |
| 4d524300317706e8 | Nazario | 0.028703 | 0b0 - f0d - 0b0 - a0b0 - 0a0d0c 0fb0 - d0 - 0b0c - 0a0 - 0cd0d0e0b0 0e0a0f - ca0 - 0d0 - a0c - d0bb0b0 0e0ed0 - 0ea0 - 0ce - a0 - 0b0a 0db0 - 0e0 - 0b0 - aca0 - a0deb0c0 0b0e0d - 0c0 - 0c0d - a0a0 - 0 |
| 373e542ca2c63dab | Nazario | 0.055458 | this is a voice message . ​ f ​ r ​ o ​ m ​ : ​ ( ​ 0 ​ 0 ​ 0 ​ ) 0 ​ 0 ​ 0 ​ &#42; ​ &#42; ​ &#42; ​ d ​ a ​ t ​ e : fri , november 0 , 0 du ​ r ​ a ​ t ​ i ​ o ​ n ​ : ​ 0 ​ 0 ​ s ​ ec ​ ( ​ s ​ ) |
| da997e63957d50f5 | Nazario | 0.129312 | re : - coronavirus outbreak in your city ( emergency ) april 0 , 0cdchan - 0 dear &lt;email&gt; , the centers for disease control and prevention ( cdc ) has established an incident management system to clos |
| a7d4424100a6d622 | Nazario | 0.215109 | re : maintenance services . to all , due to routine maintenance and enhancements , the following programs or systems access will not be available for use . network systems access from district desktop |
| 93a21f4891835073 | Nazario | 0.216174 | don't delete this message - folder internal data this text is part of the internal format of your mail folder , and is not a real message . it is created automatically by the mail system software . if |
| 2640f7af6d0afb55 | Nigerian_Fraud | 0.220414 | flight dear sir / mdm . good'day and how are you ? i'm dr raymond dennis the ceo budget trip international . could you please check through these group requests and get back to me on how best you assi |
| cc2fae4b5e09a5be | Nazario | 0.231461 | fw : mould purchase order - order # 0 good morning , i have been trying to send you this file but was unsuccessful with attaching them to my email because the file is too large , then i manage to uplo |
| db365e3ab7e36816 | Nazario | 0.246695 | re : { bn - 0 # } hello kindly find attached for payment confirmation . thanks chan wi |

### Yanlış pozitifler · En emin 10 tahmin

| sample_id | Kaynak | Phishing olasılığı | text_clean (ilk 200 karakter) |
| --- | --- | --- | --- |
| cd778f3989cb3544 | CEAS_08 | 0.979944 | your 0 year - end summary your year - end summary your account number ending : - 0 dear ted markowitz , we are pleased to confirm that your 0 year - end summary for charges on your fidelity american e |
| 4a02b4197f733ef7 | Enron | 0.933365 | warning : your mailbox is approaching the size limit this warning is sent automatically to inform you that your mailbox is approaching the maximum size limit . your mailbox size is currently 0 kb . ma |
| 452e26996600c079 | Enron | 0.819531 | tech - &lt;email&gt; : problems retrieving mail daren i guess i need help with this too ! love you - begin forwarded message - from : tech - &lt;email&gt; to : subject : problems retrieving mail date : message -  |
| 8f750c714f363671 | CEAS_08 | 0.748194 | fwd : skype : 0 days to save your credit do i have to do anything to this ? and please order the wipes . begin forwarded message : from : skype date : 0 january 0 0 : 0 : 0 pm to : &lt;email&gt; subject : s |
| c4262c4ec8789325 | Ling | 0.717355 | re : 0 . 0 help re : iaupe ? hay alguien que sepa como se puede comunicar con los ordenadores de la universidad de texas ? es que busco informacion sobre el programa de educacion bilingue de los disti |

## Modeller arasında hata örtüşmesi

Tek model için tahmin mevcut (TF-IDF + LR, 20 test hatası).

## Genel spam üzerinde phishing alarmı

Her model aynı spam örneklemiyle değerlendirildi. Kaynağa göre katmanlı örneklemenin hedefi 3000 e-posta ve rastgelelik tohumu 42. Her modelin kayıtlı eşiği kullanıldı.

| Model | Kaynak | Örnek | Phishing tahmini | Phishing tahmini (%) | Eşik |
| --- | --- | --- | --- | --- | --- |
| TF-IDF + LR | CEAS_08 | 1469 | 11 | 0.75% | 0.630166 |
| TF-IDF + LR | Enron | 1330 | 125 | 9.40% | 0.630166 |
| TF-IDF + LR | Ling | 44 | 0 | 0.00% | 0.630166 |
| TF-IDF + LR | SpamAssasin | 157 | 8 | 5.10% | 0.630166 |

- BiLSTM atlandı. PyTorch yerel ortamda yüklenemedi.
- DistilBERT atlandı. PyTorch yerel ortamda yüklenemedi.

## Gözlemler

- TF-IDF + LR, 6427 test örneğinde 15 yanlış negatif ve 5 yanlış pozitif üretti.
- TF-IDF + LR, genel spam örneklerinin 144/3000 tanesini (4.80%) phishing olarak işaretledi.
