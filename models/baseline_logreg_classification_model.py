def load_model():
    """Linear baseline: scaled logistic regression.

    Run this first when comparing algorithms. If AUC stays near chance, the
    features/labels are the bottleneck, not the tree model.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        ),
    )
