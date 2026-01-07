from typing import Dict, List, Tuple


def build_region_index(edges: List[Tuple[str, str]]) -> Dict[str, int]:
    regions = sorted({r for e in edges for r in e})
    return {name: i for i, name in enumerate(regions)}


def build_edge_index(edges: List[Tuple[str, str]], region2idx: Dict[str, int]):
    src, dst = [], []
    for a, b in edges:
        ia, ib = region2idx[a], region2idx[b]
        src += [ia, ib]
        dst += [ib, ia]
    import torch
    return torch.tensor([src, dst], dtype=torch.long)
