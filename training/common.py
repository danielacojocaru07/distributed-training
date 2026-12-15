import csv

import os
import torch
import torch.distributed as dist
import torch.nn.functional as F

import config
from data.mnist import load_mnist, make_loader
from model.model import MLP
from utils import set_seed


def init_process(rank, world_size):
    os.environ["MASTER_ADDR"] = config.MASTER_ADDR
    os.environ["MASTER_PORT"] = config.MASTER_PORT
    os.environ["USE_LIBUV"] = "0"
    torch.set_num_threads(config.TORCH_THREADS)
    dist.init_process_group(config.BACKEND, rank=rank, world_size=world_size)


def build(params, shard, num_shards):
    set_seed(params["seed"])
    model = MLP(config.INPUT_SIZE, params["hidden"], config.NUM_CLASSES)
    train_loader = make_loader(load_mnist(train=True), shard, num_shards, params["batch_size"], shuffle=True, seed=params["seed"])
    test_loader = make_loader(load_mnist(train=False), 0, 1, config.EVAL_BATCH_SIZE, shuffle=False, seed=params["seed"])
    return model, train_loader, test_loader


@torch.no_grad()
def evaluate(model, test_loader):
    model.eval()
    total_loss, correct = 0.0, 0
    for x, y in test_loader:
        out = model(x)
        total_loss += F.cross_entropy(out, y, reduction="sum").item()
        correct += (out.argmax(dim=1) == y).sum().item()
    n = len(test_loader.dataset)
    return total_loss / n, correct / n


def save_results(rows, params):
    path = config.RESULTS_DIR / f"{params['setup']}_N{params['workers']}_H{params['hidden']}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved results to {path}")


# For PS asynchronous training
def get_flat_params(model):
    return torch.cat([p.data.view(-1) for p in model.parameters()])


def set_flat_params(model, flat):
    start = 0
    for p in model.parameters():
        p.data.copy_(flat[start:start + p.numel()].view_as(p))
        start += p.numel()


def get_flat_grads(model):
    return torch.cat([p.grad.view(-1) for p in model.parameters()])


def set_flat_grads(model, flat):
    start = 0
    for p in model.parameters():
        p.grad = flat[start:start + p.numel()].view_as(p).clone()
        start += p.numel()


def num_bytes(tensor):
    return tensor.numel() * tensor.element_size()
