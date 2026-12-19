import argparse
import torch.multiprocessing as mp

import config
from data.mnist import download_mnist
from training import allreduce, builtin_allreduce, ddp, ps_async, ps_sync, single


def parse_args():
    parser = argparse.ArgumentParser(description="Distributed training: parameter server vs. all-reduce")
    parser.add_argument("--setup", required=True, choices=config.SETUPS)
    parser.add_argument("--workers", type=int, default=config.WORKERS)
    parser.add_argument("--hidden", type=int, default=config.HIDDEN_SIZE)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LR)
    parser.add_argument("--seed", type=int, default=config.SEED)
    
    return parser.parse_args()


def main():
    args = parse_args()
    params = {
        "setup": args.setup,
        "workers": args.workers,
        "hidden": args.hidden,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
    }
    download_mnist()

    if params["setup"] == "single":
        single.run(params)
    elif params["setup"] == "ps_sync":
        world_size = params["workers"] + 1  # workers + server
        mp.spawn(ps_sync.run, args=(world_size, params), nprocs=world_size) 
    elif params["setup"] == "ps_async":
        world_size = params["workers"] + 1  # workers + server
        mp.spawn(ps_async.run, args=(world_size, params), nprocs=world_size)
    elif params["setup"] == "allreduce":
        world_size = params["workers"]
        mp.spawn(allreduce.run, args=(world_size, params), nprocs=world_size)
    elif params["setup"] == "builtin_allreduce":
        world_size = params["workers"]
        mp.spawn(builtin_allreduce.run, args=(world_size, params), nprocs=world_size)
    elif params["setup"] == "ddp":
        world_size = params["workers"]
        mp.spawn(ddp.run, args=(world_size, params), nprocs=world_size)


if __name__ == "__main__":
    main()