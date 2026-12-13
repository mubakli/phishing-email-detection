"""Word n-gram TF-IDF and logistic regression baseline."""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline, make_pipeline


def train_tfidf_lr(train: pd.DataFrame, val: pd.DataFrame, config: dict) -> Pipeline:
    """Fit the vocabulary on training data and select C by validation PR-AUC."""
    vectorizer = TfidfVectorizer(
        tokenizer=str.split,
        token_pattern=None,
        lowercase=False,
        ngram_range=tuple(config["ngram_range"]),
        max_features=config["max_features"],
        sublinear_tf=config["sublinear_tf"],
    )
    train_features = vectorizer.fit_transform(train["text_clean"])
    val_features = vectorizer.transform(val["text_clean"])
    # Newer scikit-learn exposes the reciprocal regularization strength as alpha.
    uses_alpha = "alpha" in LogisticRegression().get_params()
    best_score = -1.0
    for c in config["c_values"]:
        regularization = {"alpha": 1 / c} if uses_alpha else {"C": c}
        classifier = LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=config["seed"], **regularization,
        )
        classifier.fit(train_features, train["label"])
        probabilities = classifier.predict_proba(val_features)[:, 1]
        score = average_precision_score(val["label"], probabilities)
        print(f"C={c:g}: validation PR-AUC {score:.4f}")
        if score > best_score:
            best_score = score
            best_classifier = classifier
            best_c = c
    print(f"Selected C={best_c:g}")
    return make_pipeline(vectorizer, best_classifier)
