import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import config
from data.mnist import download_mnist
from training import allreduce, builtin_allreduce, ddp, single
from training.common import init_process


def _ring_worker(rank, world_size, size):
    init_process(rank, world_size)
    torch.manual_seed(100 + rank)
    tensor = torch.randn(size)
    expected = tensor.clone()

    dist.all_reduce(expected)
    allreduce.ring_allreduce(tensor)

    assert torch.allclose(tensor, expected, atol=1e-5, rtol=1e-5), (
        f"rank {rank}: ring_allreduce mismatch (max diff {(tensor - expected).abs().max().item()})"
    )
    dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("size", [1000, 1001])
def test_ring_matches_builtin(world_size, size):
    mp.spawn(_ring_worker, args=(world_size, size), nprocs=world_size)


def _read_last_row(csv_path):
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    return rows[-1]


@pytest.mark.parametrize("setup,run_fn", [
    ("allreduce", allreduce.run),
    ("builtin_allreduce", builtin_allreduce.run),
    ("ddp", ddp.run),
])
@pytest.mark.parametrize("world_size", [2, 4])
def test_allreduce_matches_single(setup, run_fn, world_size):
    download_mnist()
    hidden = 64
    epochs = 1
    batch_size = 128

    single_params = {
        "setup": "single",
        "workers": 1,
        "hidden": hidden,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": config.LR,
        "seed": config.SEED,
    }
    single.run(single_params)

    ar_params = {
        "setup": setup,
        "workers": world_size,
        "hidden": hidden,
        "epochs": epochs,
        "batch_size": batch_size // world_size,
        "lr": config.LR,
        "seed": config.SEED,
    }
    mp.spawn(run_fn, args=(world_size, ar_params), nprocs=world_size)

    single_row = _read_last_row(config.RESULTS_DIR / f"single_N1_H{hidden}.csv")
    ar_row = _read_last_row(config.RESULTS_DIR / f"{setup}_N{world_size}_H{hidden}.csv")

    assert float(ar_row["test_loss"]) == pytest.approx(float(single_row["test_loss"]), abs=1e-3)
    assert float(ar_row["accuracy"]) == pytest.approx(float(single_row["accuracy"]), abs=1e-3)
