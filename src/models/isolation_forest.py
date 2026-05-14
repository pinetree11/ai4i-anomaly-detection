from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def fit_isolation_forest(x, contamination: float = 0.0339, random_state: int = 42):
    """Fit an Isolation Forest baseline and return model, scaler, anomaly scores."""
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    model = IsolationForest(
        n_estimators=300,
        contamination=contamination,
        random_state=random_state,
    )
    model.fit(x_scaled)
    scores = -model.score_samples(x_scaled)
    return model, scaler, scores

