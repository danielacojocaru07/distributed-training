import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from training.common import (
    build,
    evaluate,
    init_process,
    save_results,
)


def run(rank, world_size, params):
    """S5: data-parallel training with PyTorch DistributedDataParallel (DDP)."""
    init_process(rank, world_size)
    model, train_loader, test_loader = build(params, shard=rank, num_shards=world_size)
    grad_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    bytes_per_step = 2 * (world_size - 1) / world_size * grad_bytes

    model = DistributedDataParallel(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=params["lr"])

    rows = []
    for epoch in range(1, params["epochs"] + 1):
        train_loader.sampler.set_epoch(epoch)
        model.train()

        start = time.perf_counter()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
        epoch_time = time.perf_counter() - start

        if rank == 0:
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
                "comm_time": 0.0,
                "bytes_per_step": bytes_per_step,
            })

    if rank == 0:
        save_results(rows, params)

    dist.destroy_process_group()
