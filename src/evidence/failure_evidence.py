import numpy as np

def compute_failure_evidence(errors):
    trend = np.gradient(errors)
    accel = np.gradient(trend)

    FEI = 0.6 * errors + 0.3 * trend + 0.1 * accel
    return FEI
