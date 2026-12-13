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

## BiLSTM

### Kaynağa göre test sonuçları

| Kaynak | Gerçek sınıf | Örnek | Phishing tahmini | Meşru tahmini | Ölçüt | Oran |
| --- | --- | --- | --- | --- | --- | --- |
| CEAS_08 | Meşru | 2568 | 1 | 2567 | Yanlış pozitif oranı | 0.04% |
| Enron | Meşru | 2169 | 2 | 2167 | Yanlış pozitif oranı | 0.09% |
| Ling | Meşru | 360 | 0 | 360 | Yanlış pozitif oranı | 0.00% |
| Nazario | Phishing | 229 | 204 | 25 | Duyarlılık | 89.08% |
| Nigerian_Fraud | Phishing | 489 | 479 | 10 | Duyarlılık | 97.96% |
| SpamAssasin | Meşru | 612 | 0 | 612 | Yanlış pozitif oranı | 0.00% |

### Yanlış negatifler · En emin 10 tahmin

| sample_id | Kaynak | Phishing olasılığı | text_clean (ilk 200 karakter) |
| --- | --- | --- | --- |
| 0c9f56d5dba7aee5 | Nigerian_Fraud | 0.000122 | re : &lt;name&gt; costumes no luck this weekend with light colored or brown sweats . we looked in the mall , target and kohl and only some dark colored sweats . there are lots of clothes in khaki colored -  |
| 2179a221ae698c50 | Nigerian_Fraud | 0.000384 | low relative humidity . the cream of the crop for 0 - get in early ! dsdi is set to rock your portfolio ! dsi direct sales , inc . symbol : dsdi price : $ 0 . 0 there is a massive promotion underway t |
| cc2fae4b5e09a5be | Nazario | 0.004945 | fw : mould purchase order - order # 0 good morning , i have been trying to send you this file but was unsuccessful with attaching them to my email because the file is too large , then i manage to uplo |
| ab78c9f43bebdf0a | Nazario | 0.012440 | paid invoice &amp; credit card receipt load instructions attached a printer friendly attachment is now included with each email . click on the attachment to open or save the printer friendly version of yo |
| 69ef857dca5bacda | Nazario | 0.018870 | - sehr geehrter beg ü nstigter , sie wurden f ü r eine spende von warren buffett charitable foundation ausgew ä hlt mein name ist warren e . buffett , ein philanthrop , der ceo und vorsitzende der war |
| da997e63957d50f5 | Nazario | 0.020925 | re : - coronavirus outbreak in your city ( emergency ) april 0 , 0cdchan - 0 dear &lt;email&gt; , the centers for disease control and prevention ( cdc ) has established an incident management system to clos |
| a7d4424100a6d622 | Nazario | 0.034635 | re : maintenance services . to all , due to routine maintenance and enhancements , the following programs or systems access will not be available for use . network systems access from district desktop |
| 790d6128ec78538a | Nazario | 0.037831 | re ; internal email problems . attention ; there a scheduled migration on all staff outlook web app to office 0 from the 0nd - 0th of october . you may experience difficulty logging in between 0 : 0 a |
| db365e3ab7e36816 | Nazario | 0.042704 | re : { bn - 0 # } hello kindly find attached for payment confirmation . thanks chan wi |
| 644a59801301ae30 | Nazario | 0.051163 | having some trouble with your billing information n 0 0 / 0 / 0 0 : 0 : 0 am |

### Yanlış pozitifler · En emin 10 tahmin

| sample_id | Kaynak | Phishing olasılığı | text_clean (ilk 200 karakter) |
| --- | --- | --- | --- |
| cd778f3989cb3544 | CEAS_08 | 0.999731 | your 0 year - end summary your year - end summary your account number ending : - 0 dear ted markowitz , we are pleased to confirm that your 0 year - end summary for charges on your fidelity american e |
| 4a02b4197f733ef7 | Enron | 0.999567 | warning : your mailbox is approaching the size limit this warning is sent automatically to inform you that your mailbox is approaching the maximum size limit . your mailbox size is currently 0 kb . ma |
| 3650eb43b0a51fda | Enron | 0.998741 | e - mail louise , did you get my e - mail from earlier , as i was hoping to hear back from you ? david |

## DistilBERT

### Kaynağa göre test sonuçları

| Kaynak | Gerçek sınıf | Örnek | Phishing tahmini | Meşru tahmini | Ölçüt | Oran |
| --- | --- | --- | --- | --- | --- | --- |
| CEAS_08 | Meşru | 2568 | 4 | 2564 | Yanlış pozitif oranı | 0.16% |
| Enron | Meşru | 2169 | 2 | 2167 | Yanlış pozitif oranı | 0.09% |
| Ling | Meşru | 360 | 2 | 358 | Yanlış pozitif oranı | 0.56% |
| Nazario | Phishing | 229 | 221 | 8 | Duyarlılık | 96.51% |
| Nigerian_Fraud | Phishing | 489 | 486 | 3 | Duyarlılık | 99.39% |
| SpamAssasin | Meşru | 612 | 0 | 612 | Yanlış pozitif oranı | 0.00% |

### Yanlış negatifler · En emin 10 tahmin

| sample_id | Kaynak | Phishing olasılığı | text_clean (ilk 200 karakter) |
| --- | --- | --- | --- |
| 0c9f56d5dba7aee5 | Nigerian_Fraud | 0.000135 | re : &lt;name&gt; costumes no luck this weekend with light colored or brown sweats . we looked in the mall , target and kohl and only some dark colored sweats . there are lots of clothes in khaki colored -  |
| 2179a221ae698c50 | Nigerian_Fraud | 0.000384 | low relative humidity . the cream of the crop for 0 - get in early ! dsdi is set to rock your portfolio ! dsi direct sales , inc . symbol : dsdi price : $ 0 . 0 there is a massive promotion underway t |
| a7d4424100a6d622 | Nazario | 0.001526 | re : maintenance services . to all , due to routine maintenance and enhancements , the following programs or systems access will not be available for use . network systems access from district desktop |
| 773f484d2b3dbca9 | Nazario | 0.006428 | we're having some trouble with your current billing information # _ 0 0 / 0 / 0 0 : 0 : 0 pm |
| e49457d850fd6fe2 | Nazario | 0.007392 | we're having some trouble with your current billing information # _ 0 0 / 0 / 0 0 : 0 : 0 am |
| 4d524300317706e8 | Nazario | 0.008724 | 0b0 - f0d - 0b0 - a0b0 - 0a0d0c 0fb0 - d0 - 0b0c - 0a0 - 0cd0d0e0b0 0e0a0f - ca0 - 0d0 - a0c - d0bb0b0 0e0ed0 - 0ea0 - 0ce - a0 - 0b0a 0db0 - 0e0 - 0b0 - aca0 - a0deb0c0 0b0e0d - 0c0 - 0c0d - a0a0 - 0 |
| d355ce773d05f258 | Nazario | 0.009545 | special security notice posted : tue , may 0 , 0 ere / &#42; general style resets &#42; / html { - webkit - text - size - adjust : none ; - ms - text - size - adjust : none ; } body { width : 0 % ; height : 0 |
| 373e542ca2c63dab | Nazario | 0.014350 | this is a voice message . ​ f ​ r ​ o ​ m ​ : ​ ( ​ 0 ​ 0 ​ 0 ​ ) 0 ​ 0 ​ 0 ​ &#42; ​ &#42; ​ &#42; ​ d ​ a ​ t ​ e : fri , november 0 , 0 du ​ r ​ a ​ t ​ i ​ o ​ n ​ : ​ 0 ​ 0 ​ s ​ ec ​ ( ​ s ​ ) |
| 644a59801301ae30 | Nazario | 0.044728 | having some trouble with your billing information n 0 0 / 0 / 0 0 : 0 : 0 am |
| a303ede975be3cb9 | Nigerian_Fraud | 0.413598 | mead post from &lt;email&gt; requires approval as list administrator , your authorization is requested for the following mailing list posting : list : &lt;email&gt; from : &lt;email&gt; subject : help please . reason : |

### Yanlış pozitifler · En emin 10 tahmin

| sample_id | Kaynak | Phishing olasılığı | text_clean (ilk 200 karakter) |
| --- | --- | --- | --- |
| 4a02b4197f733ef7 | Enron | 0.973015 | warning : your mailbox is approaching the size limit this warning is sent automatically to inform you that your mailbox is approaching the maximum size limit . your mailbox size is currently 0 kb . ma |
| cd778f3989cb3544 | CEAS_08 | 0.964898 | your 0 year - end summary your year - end summary your account number ending : - 0 dear ted markowitz , we are pleased to confirm that your 0 year - end summary for charges on your fidelity american e |
| e2168887f9844fa9 | Ling | 0.895068 | jornadas lenguaje , ciencia y sociedad con motivo de la investidura del profesor noam chomsky como doctor honoriscausa por la universitat rovira i virgili , van a tener lugar en tarragona durante los  |
| b7102852a1b4a226 | CEAS_08 | 0.822232 | get your business credit report and scores ! the best person to watch over your business is you ! business creditsecure from american express learn more &lt;url&gt; it easier to grow your business when you  |
| 21bfa0e16bcc500c | Ling | 0.809431 | urgent ! " lehrstuhl fuer allgemeine sprachwissenschaft " vacancy urgent ! please do not send in applications yet . the official period for application has not yet begun . it is expected to begin mid  |
| 3ffffd1d6dcad935 | Enron | 0.792084 | please note my new email address effective today , please send future correspondence to me at : &lt;email&gt; . |
| c30ffcec0850879e | CEAS_08 | 0.692428 | your inbox has feelings , too . let us take care of it with dell new e - mail subscription center , if you update your preferences , we'll send you more relevant e - mails customized to your business  |
| bac342c8a87ab7f1 | CEAS_08 | 0.647936 | postfix sending mail to just other mail server dear all , i have my debian + postfix mail server , and it has to be an internal mail server . it shouldn't send mail to internet , just to another mail  |

## Modeller arasında hata örtüşmesi

6427 ortak test örneğinin 11 tanesinde tüm modeller hata yaptı.

| Model | Ortak örneklerde hata | Yalnızca bu modelin hatası |
| --- | --- | --- |
| TF-IDF + LR | 20 | 4 |
| BiLSTM | 38 | 22 |
| DistilBERT | 19 | 8 |

## Genel spam üzerinde phishing alarmı

Her model aynı spam örneklemiyle değerlendirildi. Kaynağa göre katmanlı örneklemenin hedefi 3000 e-posta ve rastgelelik tohumu 42. Her modelin kayıtlı eşiği kullanıldı.

| Model | Kaynak | Örnek | Phishing tahmini | Phishing tahmini (%) | Eşik |
| --- | --- | --- | --- | --- | --- |
| TF-IDF + LR | CEAS_08 | 1469 | 11 | 0.75% | 0.630166 |
| TF-IDF + LR | Enron | 1330 | 125 | 9.40% | 0.630166 |
| TF-IDF + LR | Ling | 44 | 0 | 0.00% | 0.630166 |
| TF-IDF + LR | SpamAssasin | 157 | 8 | 5.10% | 0.630166 |
| BiLSTM | CEAS_08 | 1469 | 78 | 5.31% | 0.958169 |
| BiLSTM | Enron | 1330 | 147 | 11.05% | 0.958169 |
| BiLSTM | Ling | 44 | 0 | 0.00% | 0.958169 |
| BiLSTM | SpamAssasin | 157 | 13 | 8.28% | 0.958169 |
| DistilBERT | CEAS_08 | 1469 | 198 | 13.48% | 0.610952 |
| DistilBERT | Enron | 1330 | 266 | 20.00% | 0.610952 |
| DistilBERT | Ling | 44 | 6 | 13.64% | 0.610952 |
| DistilBERT | SpamAssasin | 157 | 28 | 17.83% | 0.610952 |

## Gözlemler

- TF-IDF + LR, 6427 test örneğinde 15 yanlış negatif ve 5 yanlış pozitif üretti.
- BiLSTM, 6427 test örneğinde 35 yanlış negatif ve 3 yanlış pozitif üretti.
- DistilBERT, 6427 test örneğinde 11 yanlış negatif ve 8 yanlış pozitif üretti.
- 6427 ortak test örneğinin 11 tanesinde tüm modeller hata yaptı.
- TF-IDF + LR, genel spam örneklerinin 144/3000 tanesini (4.80%) phishing olarak işaretledi.
- BiLSTM, genel spam örneklerinin 238/3000 tanesini (7.93%) phishing olarak işaretledi.
- DistilBERT, genel spam örneklerinin 498/3000 tanesini (16.60%) phishing olarak işaretledi.
