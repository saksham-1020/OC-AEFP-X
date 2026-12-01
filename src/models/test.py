import numpy as np

def test_model(model, scaler, df, sensors):
    X = scaler.transform(df[sensors])
    recon = model.predict(X)
    errors = np.mean((X - recon) ** 2, axis=1)
    return errors
