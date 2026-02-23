"""
CIFAR-10 dataset - Manual batch loader + indexable dataset for certification.
"""

import jittor as jt
import numpy as np
import pickle
import os
from typing import List

DATASETS = ["cifar10", "imagenet"]


# ============================================================
# SimpleBatchLoader: for training (yields jt.Var batches)
# ============================================================
class SimpleBatchLoader:
    def __init__(self, data, labels, batch_size=128, shuffle=True):
        self.data = data
        self.labels = labels
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.n = len(data)

    def __iter__(self):
        indices = np.arange(self.n)
        if self.shuffle:
            np.random.shuffle(indices)
        for start in range(0, self.n, self.batch_size):
            end = min(start + self.batch_size, self.n)
            idx = indices[start:end]
            batch_data = np.array(self.data[idx], dtype=np.float32, copy=True)
            batch_labels = np.array(self.labels[idx], dtype=np.int32, copy=True)
            yield jt.array(batch_data), jt.array(batch_labels)

    def __len__(self):
        return (self.n + self.batch_size - 1) // self.batch_size


# ============================================================
# IndexableDataset: for certification (supports dataset[i])
# ============================================================
class IndexableDataset:
    """Supports dataset[i] access, returns (numpy_image, int_label)."""

    def __init__(self, data, labels):
        self.data = data      # (N, 3, 32, 32) float32 [0,1]
        self.labels = labels   # (N,) int32

    def __getitem__(self, index):
        img = self.data[index].copy()       # (3, 32, 32) float32
        label = int(self.labels[index])
        return img, label

    def __len__(self):
        return len(self.data)


# ============================================================
# Data loading
# ============================================================
def load_cifar10_numpy(root='./dataset_cache', train=True, download=True):
    data_dir = os.path.join(root, 'cifar-10-batches-py')
    if not os.path.exists(data_dir):
        if download:
            _download_and_extract(root)
        else:
            raise RuntimeError(f"Dataset not found at {data_dir}")

    if train:
        data_list, labels_list = [], []
        for i in range(1, 6):
            with open(os.path.join(data_dir, f'data_batch_{i}'), 'rb') as f:
                batch = pickle.load(f, encoding='bytes')
            data_list.append(batch[b'data'])
            labels_list.extend(batch[b'labels'])
        data = np.vstack(data_list)
        labels = np.array(labels_list, dtype=np.int32)
    else:
        with open(os.path.join(data_dir, 'test_batch'), 'rb') as f:
            batch = pickle.load(f, encoding='bytes')
        data = batch[b'data']
        labels = np.array(batch[b'labels'], dtype=np.int32)

    data = np.ascontiguousarray(data.reshape(-1, 3, 32, 32).astype(np.float32) / 255.0)
    labels = np.ascontiguousarray(labels)

    print(f"Loaded {'train' if train else 'test'}: shape={data.shape}, "
          f"range=[{data.min():.4f},{data.max():.4f}], mean={data.mean():.4f}, std={data.std():.4f}")
    return data, labels


def _download_and_extract(root):
    import urllib.request, tarfile
    print("Downloading CIFAR-10...")
    url = 'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz'
    tar_file = os.path.join(root, 'cifar-10-python.tar.gz')
    os.makedirs(root, exist_ok=True)
    urllib.request.urlretrieve(url, tar_file)
    with tarfile.open(tar_file, 'r:gz') as tar:
        tar.extractall(root)
    os.remove(tar_file)
    print("Dataset ready!")


def get_dataset(dataset, split, batch_size=128):
    """Get dataset as SimpleBatchLoader (for training)."""
    if dataset == "cifar10":
        train = (split == "train")
        data, labels = load_cifar10_numpy(root='./dataset_cache', train=train, download=True)
        return SimpleBatchLoader(data, labels, batch_size=batch_size, shuffle=train)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def get_indexable_dataset(dataset, split):
    """Get dataset as IndexableDataset (for certification, supports dataset[i])."""
    if dataset == "cifar10":
        train = (split == "train")
        data, labels = load_cifar10_numpy(root='./dataset_cache', train=train, download=True)
        return IndexableDataset(data, labels)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def get_num_classes(dataset):
    if dataset == "cifar10":
        return 10
    elif dataset == "imagenet":
        return 1000
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


class NormalizeLayer(jt.nn.Module):
    def __init__(self, means: List[float], sds: List[float]):
        super().__init__()
        self._means = np.array(means, dtype=np.float32).reshape(1, -1, 1, 1)
        self._sds = np.array(sds, dtype=np.float32).reshape(1, -1, 1, 1)

    def execute(self, x):
        means = jt.array(self._means)
        sds = jt.array(self._sds)
        return (x - means) / sds


def get_normalize_layer(dataset):
    if dataset == "imagenet":
        return NormalizeLayer([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    elif dataset == "cifar10":
        return NormalizeLayer([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
