#!/usr/bin/env python3
"""Load a base classifier and run PREDICT on many examples from a dataset."""

import argparse
import os
import datetime
from time import time
import numpy as np
import jittor as jt
from datasets import get_indexable_dataset, DATASETS, get_num_classes
from core import Smooth
from architectures import get_architecture

parser = argparse.ArgumentParser(description='Predict on many examples')
parser.add_argument("dataset", choices=DATASETS, help="which dataset")
parser.add_argument("base_classifier", type=str, help="path to saved jittor model checkpoint")
parser.add_argument("sigma", type=float, help="noise hyperparameter")
parser.add_argument("outfile", type=str, help="output file")
parser.add_argument("--batch", type=int, default=1000, help="batch size")
parser.add_argument("--skip", type=int, default=1, help="how many examples to skip")
parser.add_argument("--max", type=int, default=-1, help="stop after this many examples")
parser.add_argument("--split", choices=["train", "test"], default="test", help="train or test set")
parser.add_argument("--N", type=int, default=100000, help="number of samples to use")
parser.add_argument("--alpha", type=float, default=0.001, help="failure probability")
parser.add_argument("--gpu", action="store_true", default=False, help="use GPU")
args = parser.parse_args()

if __name__ == "__main__":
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

    # Create smoothed classifier
    smoothed_classifier = Smooth(base_classifier, get_num_classes(args.dataset), args.sigma)

    # Prepare output file
    os.makedirs(os.path.dirname(args.outfile) if os.path.dirname(args.outfile) else '.', exist_ok=True)
    f = open(args.outfile, 'w')
    print("idx\tlabel\tpredict\tcorrect\ttime", file=f, flush=True)

    # Load dataset (indexable version)
    dataset = get_indexable_dataset(args.dataset, args.split)
    print(f"Dataset: {args.dataset} {args.split}, {len(dataset)} samples")
    print(f"Predicting with sigma={args.sigma}, N={args.N}, alpha={args.alpha}")

    total = 0
    correct = 0

    for i in range(len(dataset)):
        if i % args.skip != 0:
            continue
        if i == args.max:
            break

        (x_np, label) = dataset[i]
        x = jt.array(x_np)

        before_time = time()
        prediction = smoothed_classifier.predict(x, args.N, args.alpha, args.batch)
        after_time = time()

        is_correct = int(prediction == label)
        time_elapsed = str(datetime.timedelta(seconds=(after_time - before_time)))

        total += 1
        if prediction != Smooth.ABSTAIN and is_correct:
            correct += 1

        print("{}\t{}\t{}\t{}\t{}".format(
            i, label, prediction, is_correct, time_elapsed), file=f, flush=True)

        if total % 10 == 0:
            print(f"[{total} done] idx={i}, label={label}, pred={prediction}, "
                  f"correct={is_correct}, time={time_elapsed}")

    f.close()

    print(f"\nPrediction complete:")
    print(f"  Total: {total}")
    print(f"  Correct: {correct}/{total} ({100*correct/max(total,1):.1f}%)")
