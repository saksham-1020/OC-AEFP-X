import numpy as np


def quantum_degradation_index(
    windowed_data,
    eps=1e-8
):
    """
    Quantum-inspired degradation index (QDI).

    Parameters
    ----------
    windowed_data : np.ndarray
        Shape (time, sensors)
    eps : float
        Numerical stability constant

    Returns
    -------
    dict with:
        qdi
        entropy
        coherence
    """

    X = np.asarray(windowed_data)

    # --- Normalize as quantum state ---
    norm = np.linalg.norm(X, axis=1, keepdims=True) + eps
    psi = X / norm

    # --- Density matrix (ρ) ---
    rho = np.mean(
        np.einsum("ti,tj->tij", psi, psi),
        axis=0
    )

    # --- Eigenvalues of density matrix ---
    eigvals = np.linalg.eigvalsh(rho)
    eigvals = np.clip(eigvals, eps, 1.0)

    # --- Von Neumann Entropy ---
    entropy = -np.sum(eigvals * np.log(eigvals))

    # --- Coherence measure ---
    coherence = np.sum(np.abs(rho)) - np.trace(np.abs(rho))

    # --- Final QDI ---
    qdi = entropy * (1 + coherence)

    return {
        "qdi": float(qdi),
        "entropy": float(entropy),
        "coherence": float(coherence)
    }
