# Source-leakage probe

TF-IDF + LR trained to predict the **source corpus** (not the label). Validation report:

```
                precision    recall  f1-score   support

       CEAS_08      0.986     0.956     0.970      2568
         Enron      0.989     0.985     0.987      2167
          Ling      0.932     0.986     0.958       360
       Nazario      0.923     0.991     0.956       230
Nigerian_Fraud      0.994     0.982     0.988       488
   SpamAssasin      0.887     0.966     0.925       611

      accuracy                          0.972      6424
     macro avg      0.952     0.978     0.964      6424
  weighted avg      0.973     0.972     0.972      6424

```

## Top-20 tokens per source

- **CEAS_08**: `>`, `python`, `opensuse`, `uai`, `wrote`, `[`, `]`, `unsubscribe`, `dev`, `hi`, `feb`, `<url>`, `postfix`, `february`, `tony`, `patch`, `rant`, `google`, `�`, `learning`
- **Enron**: `<name>`, `s`, `attached`, `'`, `louise`, `energy`, `0`, `houston`, `gas`, `cc`, `th`, `subject`, `please`, `pm`, `power`, `let`, `meeting`, `questions`, `fw`, `risk`
- **Ling**: `language`, `university`, `english`, `'`, `languages`, `linguistic`, `n't`, `linguists`, `of`, `s`, `fax`, `in`, `<name>`, `grammar`, `anyone`, `query`, `words`, `speech`, `de`, `german`
- **Nazario**: `account`, `your`, `click`, `©`, `payment`, `update`, `dear`, `email`, `utf`, `view`, `org`, `kindly`, `security`, `usaa`, `document`, `notification`, `service`, `below`, `incoming`, `customer`
- **Nigerian_Fraud**: `my`, `money`, `your`, `bank`, `mr`, `me`, `funds`, `fund`, `am`, `country`, `urgent`, `million`, `dollars`, `transaction`, `company`, `sir`, `business`, `us`, `investment`, `%`
- **SpamAssasin**: `<url>`, `url`, `0t0`, `rpm`, `>`, `maintainer`, `subscription`, `supplied`, `sep`, `exmh`, `un`, `date`, `irish`, `list`, `]`, `zzzzteana`, `razor`, `aug`, `sf`, `users`
