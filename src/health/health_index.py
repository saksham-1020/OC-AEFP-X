import numpy as np
from src.utils.normalization import min_max_norm

def compute_health_index(
    recon_error,
    fei,
    persistence,
    qdi,
    weights=(0.35, 0.25, 0.20, 0.20)
):
    """
    Health Index ∈ [0,1]
    1 = healthy, 0 = failed
    """

    r = min_max_norm(recon_error)
    f = min_max_norm(fei)
    p = min_max_norm(persistence)
    q = min_max_norm(qdi)

    degradation = (
        weights[0]*r +
        weights[1]*f +
        weights[2]*p +
        weights[3]*q
    )

    HI = 1.0 - degradation
    return np.clip(HI, 0, 1)
