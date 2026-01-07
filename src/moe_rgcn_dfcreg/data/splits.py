import numpy as np
from sklearn.model_selection import train_test_split
from typing import Dict


def make_splits(n: int, seed: int, test_size: float, val_size: float) -> Dict[str, np.ndarray]:
    idx_all = np.arange(n)

    idx_trainval, idx_test = train_test_split(idx_all, test_size=test_size, random_state=seed)

    val_frac_of_trainval = val_size / (1.0 - test_size)
    idx_train, idx_val = train_test_split(idx_trainval, test_size=val_frac_of_trainval, random_state=seed)

    return {"train": idx_train, "val": idx_val, "test": idx_test}
