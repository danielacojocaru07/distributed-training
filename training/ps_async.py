import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

from training.ps_sync import run_worker
from training.common import (build, evaluate, get_flat_params, init_process, num_bytes, save_results, set_flat_grads)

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
    
    sends_left = [0] + [params["epochs"] * steps] * num_workers
    
    def send_weights(worker):
        dist.send(get_flat_params(model), dst=worker)
        sends_left[worker] -= 1

    grads = torch.empty_like(get_flat_params(model))  # recv buffer

    rows = []
    for epoch in range(1, params["epochs"] + 1):
        start = time.perf_counter()
        if epoch == 1:  # give every worker its starting weights
            for worker in range(1, num_workers + 1):
                send_weights(worker)

        for _ in range(steps * num_workers):  # one update per gradient
            worker = dist.recv(grads)  # no src: accept from anyone, returns the sender's rank
            set_flat_grads(model, grads / num_workers)
            optimizer.step()
            if sends_left[worker] > 0:  # a finished worker is no longer waiting
                send_weights(worker)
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
            "bytes_per_step": num_workers * num_bytes(grads),
        })

    # Only a worker can measure communication time. After training, worker 1 sends its times here.
    dist.barrier()  # wait until every process has finished training
    comm_times = torch.zeros(params["epochs"])
    dist.recv(comm_times, src=1)
    for row, comm_time in zip(rows, comm_times.tolist()):
        row["comm_time"] = comm_time
    save_results(rows, params)
