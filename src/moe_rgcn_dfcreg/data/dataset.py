import os
import numpy as np
import pandas as pd
import torch
from typing import List, Optional, Dict, Any

from torch_geometric.data import Data, InMemoryDataset

from ..parsing.edge_columns import NUM_REL
from ..parsing.edge_columns import parse_edge_columns
from ..parsing.region_index import build_region_index, build_edge_index
from ..features.edge_features import extract_edge_matrix_from_row, add_summary_stats
from ..features.node_features import build_node_structural_features
from .splits import make_splits
from .scalers import fit_edge_scaler, scaler_to_schema, scaler_from_schema


class DFCDataset(InMemoryDataset):
    """
    Standard PyG dataset:
      root/
        raw/features.csv
        processed/
          schema.pt
          splits.npz
          data_train.pt
          data_val.pt
          data_test.pt
    """

    def __init__(
        self,
        root: str,
        csv_filename: str,
        target_col: str,
        id_col: Optional[str] = None,
        split: str = "train",
        seed: int = 42,
        test_size: float = 0.15,
        val_size: float = 0.15,
        scale_edge_features: bool = True,
        add_edge_summary_stats: bool = True,
        use_node_structural_feats: bool = True,
        transform=None,
        pre_transform=None,
        pre_filter=None,
    ):
        self.csv_filename = csv_filename
        self.target_col = target_col
        self.id_col = id_col
        self.split = split

        self.seed = seed
        self.test_size = test_size
        self.val_size = val_size

        self.scale_edge_features = scale_edge_features
        self.add_edge_summary_stats = add_edge_summary_stats
        self.use_node_structural_feats = use_node_structural_feats

        super().__init__(root, transform, pre_transform, pre_filter)

        self.load(self.processed_paths[0])
        self.schema: Dict[str, Any] = torch.load(self.processed_paths[1])

    @property
    def raw_file_names(self) -> List[str]:
        return [self.csv_filename]

    @property
    def processed_file_names(self) -> List[str]:
        return [f"data_{self.split}.pt", "schema.pt", "splits.npz"]

    def download(self):
        # user-managed raw data
        pass

    def process(self):
        csv_path = os.path.join(self.raw_dir, self.csv_filename)
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Missing CSV: {csv_path}")

        df = pd.read_csv(csv_path)
        if self.target_col not in df.columns:
            raise ValueError(f"target_col='{self.target_col}' not in CSV.")

        # Parse schema from columns
        feature_cols = [c for c in df.columns if c != self.target_col and (self.id_col is None or c != self.id_col)]
        edges, edge_map = parse_edge_columns(feature_cols)
        if len(edges) == 0:
            raise ValueError("No edge-regime columns detected. Check naming convention.")

        region2idx = build_region_index(edges)
        edge_index = build_edge_index(edges, region2idx)  # directed (2E)

        # Create/load splits
        splits_path = self.processed_paths[2]
        if os.path.exists(splits_path):
            s = np.load(splits_path)
            splits = {"train": s["train"], "val": s["val"], "test": s["test"]}
        else:
            splits = make_splits(len(df), self.seed, self.test_size, self.val_size)
            np.savez(splits_path, train=splits["train"], val=splits["val"], test=splits["test"])

        # Build/Load schema + scaler
        schema_path = self.processed_paths[1]
        schema = torch.load(schema_path) if os.path.exists(schema_path) else None

        feature_dim_edge = NUM_REL + (3 if self.add_edge_summary_stats else 0)

        if self.scale_edge_features:
            if schema is None or "scaler_mean" not in schema:
                # Fit scaler on TRAIN only
                df_train = df.iloc[splits["train"]].reset_index(drop=True)
                all_edges = []
                for _, row in df_train.iterrows():
                    e4 = extract_edge_matrix_from_row(row, edges, edge_map)  # [E,4]
                    e = add_summary_stats(e4) if self.add_edge_summary_stats else e4
                    all_edges.append(e)
                all_edges = np.concatenate(all_edges, axis=0)  # [train*E, F]

                scaler = fit_edge_scaler(all_edges)
                schema = {
                    "edges": edges,
                    "edge_map": edge_map,
                    "region2idx": region2idx,
                    "edge_index": edge_index,
                    "scale_edge_features": self.scale_edge_features,
                    "add_edge_summary_stats": self.add_edge_summary_stats,
                    "use_node_structural_feats": self.use_node_structural_feats,
                    **scaler_to_schema(scaler, feature_dim_edge),
                }
                torch.save(schema, schema_path)
            scaler = scaler_from_schema(schema)
        else:
            if schema is None:
                schema = {
                    "edges": edges,
                    "edge_map": edge_map,
                    "region2idx": region2idx,
                    "edge_index": edge_index,
                    "scale_edge_features": self.scale_edge_features,
                    "add_edge_summary_stats": self.add_edge_summary_stats,
                    "use_node_structural_feats": self.use_node_structural_feats,
                    "feature_dim_edge": feature_dim_edge,
                }
                torch.save(schema, schema_path)
            scaler = None

        # Select split
        if self.split not in splits:
            raise ValueError("split must be train|val|test")
        df_split = df.iloc[splits[self.split]].reset_index(drop=True)

        # Build data list
        num_nodes = len(region2idx)
        data_list: List[Data] = []

        for _, row in df_split.iterrows():
            e4 = extract_edge_matrix_from_row(row, edges, edge_map)  # [E,4]
            e = add_summary_stats(e4) if self.add_edge_summary_stats else e4  # [E,F]

            if self.scale_edge_features and scaler is not None:
                e = scaler.transform(e)

            # duplicate to directed edges
            e_dir = np.repeat(e, repeats=2, axis=0)  # [2E,F]
            edge_attr = torch.tensor(e_dir, dtype=torch.float32)

            if self.use_node_structural_feats:
                x = build_node_structural_features(edge_index, edge_attr, num_nodes).cpu()
            else:
                x = torch.zeros((num_nodes, 1), dtype=torch.float32)

            y = torch.tensor([float(row[self.target_col])], dtype=torch.float32)

            d = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)

            if self.id_col is not None and self.id_col in df.columns:
                d.sid = str(row[self.id_col])

            data_list.append(d)

        # filters/transforms
        if self.pre_filter is not None:
            data_list = [d for d in data_list if self.pre_filter(d)]
        if self.pre_transform is not None:
            data_list = [self.pre_transform(d) for d in data_list]

        self.save(data_list, self.processed_paths[0])
