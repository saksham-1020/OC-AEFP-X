import numpy as np

def compute_threshold(train_errors, percentile=95):
    return np.percentile(train_errors, percentile)
def persistence_ratio(errors, threshold):
    """
    Percentage of samples exceeding threshold
    """
    return np.mean(errors > threshold)