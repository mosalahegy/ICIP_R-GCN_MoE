import os
import torch

from torch_geometric.loader import DataLoader

from ..config import Config
from ..seed import set_seed
from ..data.dataset import DFCDataset
from ..parsing.edge_columns import REL_SUFFIXES, NUM_REL
from ..models.regressor import MoERGCNRegressor
from ..train.engine import train_one_epoch, evaluate
from ..analysis.routing import average_routing_weights


def run_train(cfg: Config):
    set_seed(cfg.seed)

    # Ensure device string is valid
    device = cfg.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    # Dataset: expects CSV at {cfg.root}/raw/{cfg.csv_filename}
    train_ds = DFCDataset(
        root=cfg.root,
        csv_filename=cfg.csv_filename,
        target_col=cfg.target_col,
        id_col=cfg.id_col,
        split="train",
        seed=cfg.seed,
        test_size=cfg.test_size,
        val_size=cfg.val_size,
        scale_edge_features=cfg.scale_edge_features,
        add_edge_summary_stats=cfg.add_edge_summary_stats,
        use_node_structural_feats=cfg.use_node_structural_feats,
    )
    val_ds = DFCDataset(cfg.root, cfg.csv_filename, cfg.target_col, cfg.id_col, "val",
                        cfg.seed, cfg.test_size, cfg.val_size,
                        cfg.scale_edge_features, cfg.add_edge_summary_stats, cfg.use_node_structural_feats)
    test_ds = DFCDataset(cfg.root, cfg.csv_filename, cfg.target_col, cfg.id_col, "test",
                         cfg.seed, cfg.test_size, cfg.val_size,
                         cfg.scale_edge_features, cfg.add_edge_summary_stats, cfg.use_node_structural_feats)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)

    sample = train_ds[0]
    node_in_dim = sample.x.size(1)
    edge_dim = sample.edge_attr.size(1)

    model = MoERGCNRegressor(
        node_in_dim=node_in_dim,
        edge_dim=edge_dim,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        num_rel=NUM_REL,
        dropout=cfg.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_val = float("inf")
    best_state = None

    for epoch in range(1, cfg.epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, device, cfg.huber_delta, cfg.ent_lambda)
        val_m = evaluate(model, val_loader, device)

        if val_m["MAE"] < best_val:
            best_val = val_m["MAE"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:03d} | train_loss={tr_loss:.4f} | val_MAE={val_m['MAE']:.4f} | val_RMSE={val_m['RMSE']:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    test_m = evaluate(model, test_loader, device)
    print(f"Best Val MAE: {best_val:.4f}")
    print(f"Test MAE: {test_m['MAE']:.4f} | Test RMSE: {test_m['RMSE']:.4f}")

    avg_gamma = average_routing_weights(model, test_loader, device, num_batches=3)
    if avg_gamma.size > 0:
        print("\nAverage routing weights (last layer):")
        for i, name in enumerate(REL_SUFFIXES):
            print(f"  {name:7s}: {avg_gamma[i]:.4f}")

    return model, {"best_val_mae": best_val, "test": test_m, "avg_gamma": avg_gamma}


if __name__ == "__main__":
    # Keep it callable; but you can also import run_train() in notebooks.
    cfg = Config()
    run_train(cfg)
