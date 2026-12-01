import numpy as np
from sklearn.cluster import KMeans

def discover_failure_modes(sensor_contributions, n_modes=3):
    """
    Groups degradation patterns into latent failure modes
    """

    X = np.array(list(sensor_contributions.values()))

    if X.ndim == 1:
        X = X.reshape(-1, 1)

    km = KMeans(
        n_clusters=n_modes,
        random_state=42,
        n_init="auto"
    )

    labels = km.fit_predict(X)

    modes = {}
    for i, (sensor, score) in enumerate(sensor_contributions.items()):
        mode = labels[i]
        modes.setdefault(mode, []).append(sensor)

    return modes
