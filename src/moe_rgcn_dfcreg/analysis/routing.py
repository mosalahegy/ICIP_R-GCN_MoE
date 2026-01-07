import numpy as np
import torch


@torch.no_grad()
def average_routing_weights(model, loader, device: str, num_batches: int = 3) -> np.ndarray:
    model.eval()
    acc = None
    n = 0

    it = iter(loader)
    for _ in range(num_batches):
        try:
            batch = next(it)
        except StopIteration:
            break
        batch = batch.to(device)
        _, gammas = model(batch)
        g = gammas[-1].mean(dim=0).detach().cpu().numpy()  # [R]

        acc = g if acc is None else acc + g
        n += 1

    if n == 0:
        return np.zeros((0,), dtype=np.float32)
    return (acc / n).astype(np.float32)
