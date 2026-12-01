import numpy as np
from src.models.oc_autoencoder import build_oc_ae
from src.config.settings import EPOCHS, BATCH_SIZE

def train_ae(X):
    model = build_oc_ae(X.shape[1], latent_dim=16)
    model.fit(
        X, X,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        verbose=1
    )
    return model
