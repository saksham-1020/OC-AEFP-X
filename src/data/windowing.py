import numpy as np

def sliding_window(X, window=20):
    """
    Apply sliding window averaging for temporal smoothing

    Parameters:
    X : numpy array (N, features)
    window : int, window size

    Returns:
    windowed_X : numpy array
    """
    windows = []
    for i in range(len(X) - window):
        windows.append(np.mean(X[i:i + window], axis=0))
    return np.array(windows)
