from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision import datasets, transforms

import config


def load_mnist(train, download=False):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((config.MNIST_MEAN,), (config.MNIST_STD,)),
    ])
    return datasets.MNIST(config.DATA_DIR, train=train, download=download, transform=transform)


def download_mnist():
    """Download once, before the worker processes start (otherwise they all download at the same time)."""
    load_mnist(train=True, download=True)
    load_mnist(train=False, download=True)


def make_loader(dataset, shard, num_shards, batch_size, shuffle, seed):
    """DataLoader that only sees part `shard` of `num_shards` equal parts of the dataset.

    DistributedSampler does the splitting: with 2 shards, shard 0 gets samples 0, 2, 4, ...
    and shard 1 gets 1, 3, 5, ... (after shuffling with the same seed in every process).
    """
    sampler = DistributedSampler(dataset, num_replicas=num_shards, rank=shard, shuffle=shuffle, seed=seed)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler)
