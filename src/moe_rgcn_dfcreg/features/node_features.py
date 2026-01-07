import torch
from torch_scatter import scatter_add
from ..parsing.edge_columns import NUM_REL


def build_node_structural_features(edge_index: torch.Tensor, edge_attr: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """
    Node features derived from edge_attr (per subject):
      - constant 1
      - total strength (L1 across regimes, first 4 dims)
      - weighted degree per regime (sum of first 4 dims)
    Output: [N, 6]
    """
    src = edge_index[0]
    ones = torch.ones((num_nodes, 1), dtype=torch.float32, device=edge_attr.device)

    regime = edge_attr[:, :NUM_REL]  # [2E,4]
    deg_regime = scatter_add(regime, src, dim=0, dim_size=num_nodes)  # [N,4]

    strength = regime.abs().sum(dim=1, keepdim=True)  # [2E,1]
    deg_strength = scatter_add(strength, src, dim=0, dim_size=num_nodes)  # [N,1]

    return torch.cat([ones, deg_strength, deg_regime], dim=1)
