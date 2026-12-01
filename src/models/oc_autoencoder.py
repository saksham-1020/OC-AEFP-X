import os
os.environ.setdefault("TEMPORARILY_DISABLE_PROTOBUF_VERSION_CHECK", "true")

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense

def build_oc_ae(input_dim, latent_dim):
    inp = Input(shape=(input_dim,))
    x = Dense(64, activation='relu')(inp)
    x = Dense(32, activation='relu')(x)
    z = Dense(latent_dim, activation='relu')(x)

    x = Dense(32, activation='relu')(z)
    x = Dense(64, activation='relu')(x)
    out = Dense(input_dim)(x)

    model = Model(inp, out)
    model.compile(optimizer='adam', loss='mse')
    return model
