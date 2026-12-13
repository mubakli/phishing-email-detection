# Test results

## Main runs

| Run | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TN | FP | FN | TP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tfidf_lr | 0.6302 | 0.9969 | 0.9929 | 0.9791 | 0.9860 | 0.9984 | 0.9968 | 5704 | 5 | 15 | 703 |

## Cross-source runs

| Run | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TN | FP | FN | TP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xs_holdout_ceas_tfidf_lr | 0.4077 | 0.9863 | 0.9553 | 0.9833 | 0.9691 | 0.9974 | 0.9955 | 2535 | 33 | 12 | 706 |
| xs_train_nazario_tfidf_lr | 0.7349 | 0.9224 | 0.7000 | 0.0286 | 0.0550 | 0.9743 | 0.7652 | 5703 | 6 | 475 | 14 |
| xs_train_nigerian_tfidf_lr | 0.2782 | 0.9710 | 1.0000 | 0.2489 | 0.3986 | 0.9433 | 0.7502 | 5709 | 0 | 172 | 57 |
