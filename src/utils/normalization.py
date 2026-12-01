import numpy as np

def min_max_norm(x):
    x = np.array(x)
    return (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8)
