import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

from training.common import (
    build,
    evaluate,
    get_flat_grads,
    init_process,
    num_bytes,
    save_results,
    set_flat_grads,
)


def ring_allreduce(tensor):
    """Replace a 1-D tensor in-place with its sum over all processes using a ring.

    Returns the number of bytes sent by this rank.
    """
    world_size = dist.get_world_size()
    if world_size == 1:
        return 0

    rank = dist.get_rank()
    right = (rank + 1) % world_size
    left = (rank - 1) % world_size

    chunks = tensor.tensor_split(world_size)
    bytes_sent = 0

    # Phase 1: reduce-scatter (N - 1 rounds)
    for i in range(world_size - 1):
        send_idx = (rank - i) % world_size
        recv_idx = (rank - i - 1) % world_size

        recv_buf = torch.empty_like(chunks[recv_idx])
        req = dist.isend(chunks[send_idx], dst=right)
        dist.recv(recv_buf, src=left)
        req.wait()

        chunks[recv_idx].add_(recv_buf)
        bytes_sent += num_bytes(chunks[send_idx])

    # Phase 2: all-gather (N - 1 rounds)
    for i in range(world_size - 1):
        send_idx = (rank + 1 - i) % world_size
        recv_idx = (rank - i) % world_size

        recv_buf = torch.empty_like(chunks[recv_idx])
        req = dist.isend(chunks[send_idx], dst=right)
        dist.recv(recv_buf, src=left)
        req.wait()

        chunks[recv_idx].copy_(recv_buf)
        bytes_sent += num_bytes(chunks[send_idx])

    return bytes_sent


def run(rank, world_size, params):
    """S3: data-parallel training with custom ring all-reduce."""
    init_process(rank, world_size)
    model, train_loader, test_loader = build(params, shard=rank, num_shards=world_size)
    optimizer = torch.optim.SGD(model.parameters(), lr=params["lr"])

    rows = []
    for epoch in range(1, params["epochs"] + 1):
        train_loader.sampler.set_epoch(epoch)
        model.train()

        start = time.perf_counter()
        comm_time = 0.0
        bytes_sent = 0
        steps = len(train_loader)

        for x, y in train_loader:
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()

            t = time.perf_counter()
            grads = get_flat_grads(model)
            bytes_sent += ring_allreduce(grads)
            set_flat_grads(model, grads / world_size)
            comm_time += time.perf_counter() - t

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
                "comm_time": comm_time,
                "bytes_per_step": bytes_sent / steps,
            })

    if rank == 0:
        save_results(rows, params)

    dist.destroy_process_group()
