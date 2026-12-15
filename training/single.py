import time

import torch
import torch.nn.functional as F

import config
from training.common import build, evaluate, save_results


def run(params):
    """S0: normal training in one process."""
    torch.set_num_threads(config.TORCH_THREADS)
    model, train_loader, test_loader = build(params, shard=0, num_shards=1)  # 1 part = all the data
    optimizer = torch.optim.SGD(model.parameters(), lr=params["lr"])

    rows = []
    for epoch in range(1, params["epochs"] + 1):
        train_loader.sampler.set_epoch(epoch)  # the sampler only reshuffles if it knows the epoch
        model.train()

        start = time.perf_counter()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
        epoch_time = time.perf_counter() - start

        test_loss, accuracy = evaluate(model, test_loader)
        print(f"epoch {epoch}: test loss {test_loss:.4f}  acc {accuracy:.4f}  time {epoch_time:.2f}s")
        rows.append({
            "setup": params["setup"],
            "workers": params["workers"],
            "hidden": params["hidden"],
            "epoch": epoch,
            "test_loss": test_loss,
            "accuracy": accuracy,
            "epoch_time": epoch_time,
        })

    save_results(rows, params)