# Distributed Training: Parameter Servers vs. All-Reduce

MLP on MNIST, data-parallel training on CPU with `torch.distributed` (gloo backend, one process per worker).
Proposal: `DS_Project_Proposal.pdf`.

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
```

## What is already there

- `data/mnist.py` — MNIST loading, `download_mnist()`, and `make_loader(...)`, which gives each worker its own part of the data (`DistributedSampler`)
- `model/mlp.py` — the MLP

Every other file holds only instructions, written as comments.

## Order to write it in

| # | File | What you learn |
|---|---|---|
| 1 | `config.py`, `utils.py` | settings; why every process needs the same seed |
| 2 | `training/common.py` (`build`, `evaluate`, saving) + `training/single.py` + `main.py` | S0: the reference run, start to finish |
| 3 | `training/common.py` (`init_process`, flat tensors) + `training/builtin_allreduce.py` | S4: processes, rank, `mp.spawn`, `dist.all_reduce` |
| 4 | `training/ddp.py` | S5: what DDP does for you |
| 5 | `training/allreduce.py` | S3: `send`/`recv`, deadlocks, the ring algorithm |
| 6 | `training/ps_sync.py` | S1: server/worker roles, the server bottleneck |
| 7 | `training/ps_async.py` | S2: receiving from any source, staleness |
| — | `tests/test_correctness.py` | write the ring test before step 5; add the "same as single" checks as you go |

Rule for checking: every synchronous setup must reach the same test loss and accuracy as `single`
after 1 epoch, because each step uses the same 128 samples, just split over the workers.

## torch.distributed calls you will need

| Call | What it does |
|---|---|
| `mp.spawn(fn, args=(world_size, params), nprocs=world_size)` | start processes; process *i* runs `fn(i, world_size, params)` |
| `dist.init_process_group("gloo", rank=..., world_size=...)` | connect the processes |
| `dist.send(t, dst=r)` / `dist.recv(t, src=r)` | send a tensor to r / wait for one from r and write it into `t` |
| `dist.recv(t)` (no `src`) | take a message from whoever sends first; returns the sender's rank |
| `dist.isend(t, dst=r)` → `req.wait()` | send without waiting |
| `dist.all_reduce(t)` | every process ends up with the sum of `t` over all processes |
| `dist.barrier()` | wait until every process reaches this line |
| `DistributedDataParallel(model)` | `backward()` also averages the gradients |
| `dist.destroy_process_group()` | disconnect at the end |

## Notes

- Windows: set `os.environ["USE_LIBUV"] = "0"` before `init_process_group`, or it fails.
  At startup PyTorch also prints `client socket has failed to connect to [<hostname>]:29500`, which is harmless.
- `_solution/` (git-ignored) holds a complete working version. Only look if you're stuck.
