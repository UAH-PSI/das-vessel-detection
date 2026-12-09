def load_model():
    """LightGBM classifier — closest drop-in alternative to the XGBoost baseline."""
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=64,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
