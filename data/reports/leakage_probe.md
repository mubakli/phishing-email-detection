# Source-leakage probe

TF-IDF + LR trained to predict the **source corpus** (not the label). Validation report:

```
                precision    recall  f1-score   support

       CEAS_08      0.976     0.955     0.965      2567
         Enron      0.987     0.979     0.983      2169
          Ling      0.921     0.967     0.943       360
       Nazario      0.921     0.965     0.942       229
Nigerian_Fraud      0.998     0.986     0.992       488
   SpamAssasin      0.880     0.951     0.914       611

      accuracy                          0.966      6424
     macro avg      0.947     0.967     0.957      6424
  weighted avg      0.967     0.966     0.967      6424

```

## Top-20 tokens per source

- **CEAS_08**: `wrote`, `python`, `unsubscribe`, `<url>`, `feb`, `:`, `opensuse`, `hi`, `postfix`, `=`, `_`, `dev`, `re`, `february`, `google`, `learning`, `tony`, `patch`, `submission`, `massey`
- **Enron**: `vince`, `<name>`, `louise`, `attached`, `houston`, `energy`, `0`, `gas`, `cc`, `th`, `subject`, `fw`, `please`, `power`, `questions`, `pm`, `thanks`, `meeting`, `let`, `kaminski`
- **Ling**: `language`, `linguistics`, `english`, `university`, `linguistic`, `languages`, `linguists`, `of`, `'`, `fax`, `words`, `speech`, `in`, `word`, `query`, `grammar`, `german`, `syntax`, `chomsky`, `anyone`
- **Nazario**: `account`, `your`, `dear`, `click`, `payment`, `email`, `©`, `update`, `notification`, `usaa`, `view`, `mailbox`, `confirm`, `security`, `kindly`, `password`, `below`, `app`, `incoming`, `delivery`
- **Nigerian_Fraud**: `my`, `your`, `bank`, `money`, `me`, `mr`, `funds`, `am`, `urgent`, `country`, `business`, `dollars`, `million`, `us`, `%`, `sir`, `company`, `transaction`, `fund`, `sum`
- **SpamAssasin**: `<url>`, `>`, `url`, `0t0`, `rpm`, `maintainer`, `subscription`, `un`, `sep`, `supplied`, `irish`, `]`, `date`, `sf`, `aug`, `users`, `list`, `razor`, `linux`, `net`
