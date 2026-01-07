import numpy as np
from typing import Dict, List, Tuple
from ..parsing.edge_columns import REL2IDX, NUM_REL


def extract_edge_matrix_from_row(
    row,
    edges: List[Tuple[str, str]],
    edge_map: Dict[Tuple[str, str], Dict[str, str]],
) -> np.ndarray:
    """
    Returns [E, 4] in REL2IDX order. Missing regimes filled with 0.
    """
    e = np.zeros((len(edges), NUM_REL), dtype=np.float32)
    for k, edge in enumerate(edges):
        cols = edge_map[edge]
        for rel, col in cols.items():
            e[k, REL2IDX[rel]] = float(row[col])
    return e


def add_summary_stats(e4: np.ndarray) -> np.ndarray:
    """
    e4: [E,4] -> [E,7] = 4 + {mag, balance, strong_weak}
    """
    # order is fixed by REL2IDX
    neg_st = e4[:, REL2IDX["neg_st"]]
    neg_wk = e4[:, REL2IDX["neg_wk"]]
    pos_st = e4[:, REL2IDX["pos_st"]]
    pos_wk = e4[:, REL2IDX["pos_wk"]]

    mag = np.abs(e4).sum(axis=1)
    balance = (pos_st + pos_wk) - (neg_st + neg_wk)
    strong_weak = (pos_st + neg_st) - (pos_wk + neg_wk)

    aug = np.stack([mag, balance, strong_weak], axis=1).astype(np.float32)
    return np.concatenate([e4.astype(np.float32), aug], axis=1)
