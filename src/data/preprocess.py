from sklearn.preprocessing import StandardScaler
from src.config.settings import HEALTHY_CYCLE_LIMIT, SELECTED_SENSORS

def extract_healthy(df):
    return df[df['cycle'] <= HEALTHY_CYCLE_LIMIT]

def scale_data(df):
    scaler = StandardScaler()
    X = df[SELECTED_SENSORS]
    Xs = scaler.fit_transform(X)
    return Xs, scaler
