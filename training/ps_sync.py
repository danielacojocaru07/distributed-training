import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

from training.common import (build, evaluate, get_flat_grads, get_flat_params, init_process, num_bytes, save_results, set_flat_grads, set_flat_params)

SERVER = 0  # rank 0 is the server, ranks 1..N are the workers


def run(rank, world_size, params):
    init_process(rank, world_size)
    num_workers = world_size - 1
    if rank == SERVER:
        run_server(num_workers, params)
    else:
        run_worker(rank, num_workers, params)
    dist.destroy_process_group()


def run_server(num_workers, params):
    model, train_loader, test_loader = build(params, shard=0, num_shards=num_workers)
    optimizer = torch.optim.SGD(model.parameters(), lr=params["lr"])
    steps = len(train_loader)  # the server doesn't train; it only needs the number of steps per epoch

    rows = []
    for epoch in range(1, params["epochs"] + 1):
        start = time.perf_counter()
        bytes_sent = 0
        for _ in range(steps):
            # 1. send the current weights to every worker
            weights = get_flat_params(model)
            for worker in range(1, num_workers + 1):
                dist.send(weights, dst=worker)
                bytes_sent += num_bytes(weights)

            # 2. receive one gradient from every worker
            grad_sum = torch.zeros_like(weights)
            for worker in range(1, num_workers + 1):
                grads = torch.empty_like(weights)  # recv writes into an existing tensor
                dist.recv(grads, src=worker)
                grad_sum += grads

            # 3. update with the average gradient
            set_flat_grads(model, grad_sum / num_workers)
            optimizer.step()
        epoch_time = time.perf_counter() - start

        test_loss, accuracy = evaluate(model, test_loader)
        print(f"epoch {epoch}: test loss {test_loss:.4f}  acc {accuracy:.4f}  time {epoch_time:.4f}")
        rows.append({
            "setup": params["setup"],
            "workers": params["workers"],
            "hidden": params["hidden"],
            "epoch": epoch,
            "test_loss": test_loss,
            "accuracy": accuracy,
            "epoch_time": epoch_time,
            "comm_time": None,                   # filled in below, from worker 1
            "bytes_per_step": bytes_sent / steps,
        })

    # Only a worker can measure communication time. After training, worker 1 sends its times here.
    dist.barrier()  # wait until every process has finished training
    comm_times = torch.zeros(params["epochs"])
    dist.recv(comm_times, src=1)
    for row, comm_time in zip(rows, comm_times.tolist()):
        row["comm_time"] = comm_time
    save_results(rows, params)


def run_worker(rank, num_workers, params):
    model, train_loader, _ = build(params, shard=rank - 1, num_shards=num_workers)  # workers are 1..N, shards 0..N-1
    weights = get_flat_params(model)  # buffer to receive the weights into

    comm_times = torch.zeros(params["epochs"])  # seconds in send/recv, per epoch
    for epoch in range(1, params["epochs"] + 1):
        train_loader.sampler.set_epoch(epoch)
        for x, y in train_loader:
            t = time.perf_counter()
            dist.recv(weights, src=SERVER)          # 1. get the current weights
            comm_times[epoch - 1] += time.perf_counter() - t
            set_flat_params(model, weights)

            model.zero_grad()                        # 2. gradient on my own batch
            F.cross_entropy(model(x), y).backward()

            t = time.perf_counter()
            dist.send(get_flat_grads(model), dst=SERVER)  # 3. send it to the server
            comm_times[epoch - 1] += time.perf_counter() - t

    dist.barrier()
    if rank == 1:
        dist.send(comm_times, dst=SERVER)