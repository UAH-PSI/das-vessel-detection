def load_model():
    """Random forest classifier with balanced class weights."""
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(
        n_estimators=500,
        max_depth=20,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
