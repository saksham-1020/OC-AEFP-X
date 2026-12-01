import numpy as np


def estimate_rul(
    errors,
    threshold,
    window=15,
    min_rate=1e-4,
    max_rul=150
):
    """
    Unsupervised Remaining Useful Life (RUL) estimator.

    Parameters
    ----------
    errors : np.ndarray
        Reconstruction error over time (1D).
    threshold : float
        Failure threshold.
    window : int
        Window size for slope estimation.
    min_rate : float
        Minimum degradation rate to avoid instability.
    max_rul : int
        Upper cap on RUL (cycles).

    Returns
    -------
    dict with:
        rul_estimate
        degradation_rate
        confidence
    """

    errors = np.asarray(errors)

    if len(errors) < window:
        return {
            "rul": max_rul,
            "rate": 0.0,
            "confidence": 0.2
        }

    # --- Smooth errors ---
    smooth_err = np.convolve(
        errors, np.ones(window) / window, mode="valid"
    )

    # --- Estimate degradation rate (slope) ---
    x = np.arange(len(smooth_err))
    slope = np.polyfit(x, smooth_err, 1)[0]

    slope = max(abs(slope), min_rate)

    current_error = smooth_err[-1]

    # --- RUL estimation ---
    rul = (threshold - current_error) / slope

    rul = int(np.clip(rul, 0, max_rul))

    # --- Confidence estimation ---
    confidence = np.clip(
        1.0 - np.std(smooth_err) * 5,
        0.3,
        0.95
    )

    return {
        "rul": rul,
        "rate": slope,
        "confidence": confidence
    }
