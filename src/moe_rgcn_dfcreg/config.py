from dataclasses import dataclass
from typing import Optional
import torch

@dataclass
class Config:
    # Paths
    root: str = "./data"                  # PyG dataset root (raw/processed)
    csv_filename: str = "dFC.csv"    # expected under {root}/raw/

    # Columns
    target_col: str = "SRS_COMMUNICATION_T"
    id_col: Optional[str] = "subject_id"

    # Split
    seed: int = 42
    test_size: float = 0.10
    val_size: float = 0.10

    # Feature engineering
    scale_edge_features: bool = True
    add_edge_summary_stats: bool = True
    use_node_structural_feats: bool = True

    # Model
    hidden_dim: int = 64
    num_layers: int = 3
    dropout: float = 0.2

    # Training
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 120
    huber_delta: float = 1.0
    ent_lambda: float = 1e-3

    # Runtime
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
