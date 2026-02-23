#!/usr/bin/env python3
"""
Certify a smoothed classifier on a dataset.
Compatible with checkpoints saved by train.py: {"arch": ..., "state_dict": ...}
"""

import argparse
import os
import datetime
from time import time
import numpy as np
import jittor as jt
from datasets import get_indexable_dataset, DATASETS, get_num_classes
from core import Smooth
from architectures import get_architecture

parser = argparse.ArgumentParser(description='Certify many examples')
parser.add_argument("dataset", choices=DATASETS, help="which dataset")
parser.add_argument("base_classifier", type=str, help="path to saved jittor model checkpoint")
parser.add_argument("sigma", type=float, help="noise hyperparameter")
parser.add_argument("outfile", type=str, help="output file")
parser.add_argument("--batch", type=int, default=1000, help="batch size")
parser.add_argument("--skip", type=int, default=1, help="how many examples to skip")
parser.add_argument("--max", type=int, default=-1, help="stop after this many examples")
parser.add_argument("--split", choices=["train", "test"], default="test", help="train or test set")
parser.add_argument("--N0", type=int, default=100)
parser.add_argument("--N", type=int, default=100000, help="number of samples to use")
parser.add_argument("--alpha", type=float, default=0.001, help="failure probability")
parser.add_argument("--gpu", action="store_true", default=False, help="use GPU")
args = parser.parse_args()

if __name__ == "__main__":
    # Set device
    if args.gpu:
        jt.flags.use_cuda = 1
    else:
        jt.flags.use_cuda = 0

    # Load checkpoint
    checkpoint = jt.load(args.base_classifier)
    base_classifier = get_architecture(checkpoint["arch"], args.dataset)
    base_classifier.load_state_dict(checkpoint["state_dict"])
    base_classifier.eval()

    print(f"Loaded model: arch={checkpoint['arch']}, dataset={args.dataset}")
    if "noise_sd" in checkpoint:
        print(f"Model trained with noise_sd={checkpoint['noise_sd']}")
    if "test_acc" in checkpoint:
        print(f"Model test accuracy: {checkpoint['test_acc']:.2f}%")

    # Create smoothed classifier
    smoothed_classifier = Smooth(base_classifier, get_num_classes(args.dataset), args.sigma)

    # Prepare output file
    os.makedirs(os.path.dirname(args.outfile) if os.path.dirname(args.outfile) else '.', exist_ok=True)
    f = open(args.outfile, 'w')
    print("idx\tlabel\tpredict\tradius\tcorrect\ttime", file=f, flush=True)

    # Load dataset (indexable version, supports dataset[i])
    dataset = get_indexable_dataset(args.dataset, args.split)
    print(f"Dataset: {args.dataset} {args.split}, {len(dataset)} samples")
    print(f"Certifying with sigma={args.sigma}, N0={args.N0}, N={args.N}, alpha={args.alpha}")
    print(f"Skip={args.skip}, max={args.max}")

    total = 0
    correct = 0
    certified = 0

    for i in range(len(dataset)):
        if i % args.skip != 0:
            continue
        if i == args.max:
            break

        # Get sample: numpy array (3, 32, 32) float32
        (x_np, label) = dataset[i]

        # Convert to jt.Var
        x = jt.array(x_np)

        before_time = time()
        prediction, radius = smoothed_classifier.certify(x, args.N0, args.N, args.alpha, args.batch)
        after_time = time()

        is_correct = int(prediction == label)
        time_elapsed = str(datetime.timedelta(seconds=(after_time - before_time)))

        total += 1
        if prediction != Smooth.ABSTAIN:
            if is_correct:
                correct += 1
                if radius > 0:
                    certified += 1

        print("{}\t{}\t{}\t{:.3}\t{}\t{}".format(
            i, label, prediction, radius, is_correct, time_elapsed), file=f, flush=True)

        if total % 10 == 0:
            print(f"[{total} done] idx={i}, label={label}, pred={prediction}, "
                  f"radius={radius:.3f}, correct={is_correct}, time={time_elapsed}")

    f.close()

    print(f"\nCertification complete:")
    print(f"  Total: {total}")
    print(f"  Correct: {correct}/{total} ({100*correct/max(total,1):.1f}%)")
    print(f"  Certified (radius>0): {certified}/{total}")
