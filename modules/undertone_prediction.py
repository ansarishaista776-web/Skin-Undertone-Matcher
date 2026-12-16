import joblib
import numpy as np
import pandas as pd


def make_features(data):
    """Turn L, a, b columns into the features our models use."""
    L, a, b = data["L"], data["a"], data["b"]
    return pd.DataFrame({
        "L": L,
        "a": a,
        "b": b,
        "chroma": np.hypot(a, b),
        "hue": np.degrees(np.arctan2(b, a)),
        "ita": np.degrees(np.arctan2(L - 50, b)),
    })


def predict_skin(lab):
    """lab is (L, a, b). Returns predicted depth and undertone."""
    features = make_features(pd.DataFrame([lab], columns=["L", "a", "b"]))
    result = {}
    for target in ["depth", "undertone"]:
        saved = joblib.load(f"models/{target}_model.pkl")
        index = int(saved["model"].predict(features)[0])
        result[target] = str(saved["classes"][index])
    return result