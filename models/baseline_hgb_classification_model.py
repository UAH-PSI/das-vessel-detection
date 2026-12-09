def load_model():
    """Sklearn histogram gradient-boosting classifier (no extra tree library)."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        max_depth=10,
        learning_rate=0.05,
        max_iter=500,
        class_weight="balanced",
        random_state=42,
    )
