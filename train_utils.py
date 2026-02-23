"""
Training utilities for Jittor.
"""

import jittor as jt
import numpy as np


class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy_numpy(output, target, topk=(1,)):
    """
    Compute accuracy using numpy (safe on any backend).
    """
    output_np = output.numpy()
    target_np = target.numpy().astype(np.int64)
    batch_size = target_np.shape[0]

    pred = np.argsort(-output_np, axis=1)

    res = []
    for k in topk:
        correct = np.any(pred[:, :k] == target_np.reshape(-1, 1), axis=1)
        res.append(float(correct.sum()) * 100.0 / batch_size)
    return res


def init_logfile(filename: str, text: str):
    with open(filename, 'w') as f:
        f.write(text + "\n")


def log(filename: str, text: str):
    with open(filename, 'a') as f:
        f.write(text + "\n")
