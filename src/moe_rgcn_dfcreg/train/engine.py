import numpy as np
import torch
from torch_geometric.loader import DataLoader

from .losses import supervised_loss, entropy_penalty
from .metrics import mae, rmse


def train_one_epoch(model, loader: DataLoader, optimizer, device: str, huber_delta: float, ent_lambda: float) -> float:
    model.train()
    total = 0.0
    n = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        yhat, gammas = model(batch)
        y = batch.y.view(-1)

        loss_reg = supervised_loss(yhat, y, delta=huber_delta)

        loss_ent = 0.0
        for g in gammas:
            loss_ent = loss_ent + entropy_penalty(g)
        loss_ent = loss_ent / max(len(gammas), 1)

        loss = loss_reg + ent_lambda * loss_ent
        loss.backward()
        optimizer.step()

        total += float(loss.detach().cpu()) * batch.num_graphs
        n += batch.num_graphs

    return total / max(n, 1)


@torch.no_grad()
def evaluate(model, loader: DataLoader, device: str):
    model.eval()
    ys, ps = [], []

    for batch in loader:
        batch = batch.to(device)
        yhat, _ = model(batch)
        ys.append(batch.y.view(-1).detach().cpu().numpy())
        ps.append(yhat.detach().cpu().numpy())

    y = np.concatenate(ys)
    p = np.concatenate(ps)

    return {"MAE": mae(y, p), "RMSE": rmse(y, p)}
