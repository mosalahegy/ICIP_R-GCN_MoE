import numpy as np
from sklearn.preprocessing import StandardScaler
from typing import Optional, Dict, Any


def fit_edge_scaler(all_edges: np.ndarray) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(all_edges)
    return scaler


def scaler_to_schema(scaler: StandardScaler, feature_dim: int) -> Dict[str, Any]:
    return {
        "scaler_mean": scaler.mean_.astype(np.float32),
        "scaler_scale": scaler.scale_.astype(np.float32),
        "feature_dim_edge": int(feature_dim),
    }


def scaler_from_schema(schema: Dict[str, Any]) -> Optional[StandardScaler]:
    if "scaler_mean" not in schema:
        return None
    scaler = StandardScaler()
    scaler.mean_ = schema["scaler_mean"]
    scaler.scale_ = schema["scaler_scale"]
    scaler.var_ = (schema["scaler_scale"] ** 2).astype(np.float32)
    scaler.n_features_in_ = int(schema["feature_dim_edge"])
    return scaler
