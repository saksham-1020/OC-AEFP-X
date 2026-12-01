import numpy as np

def domain_shift_score(X_ref, X_cur):
    mu_ref = np.mean(X_ref, axis=0)
    mu_cur = np.mean(X_cur, axis=0)
    return np.linalg.norm(mu_cur - mu_ref)
