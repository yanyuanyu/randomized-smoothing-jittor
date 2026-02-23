#!/usr/bin/env python3
"""
Training script for Jittor.
Saves checkpoints compatible with certify.py: {"arch": ..., "state_dict": ...}
"""

import argparse
import os
import shutil
import time
import numpy as np

parser = argparse.ArgumentParser(description='Jittor CIFAR/ImageNet Training')
parser.add_argument('dataset', type=str, choices=['imagenet', 'cifar10'])
parser.add_argument('arch', type=str)
parser.add_argument('outdir', type=str, help='folder to save model and training log')
parser.add_argument('--epochs', default=90, type=int)
parser.add_argument('--batch', default=128, type=int)
parser.add_argument('--lr', '--learning-rate', default=0.1, type=float, dest='lr')
parser.add_argument('--lr_step_size', type=int, default=30)
parser.add_argument('--gamma', type=float, default=0.1)
parser.add_argument('--momentum', default=0.9, type=float)
parser.add_argument('--weight-decay', '--wd', default=1e-4, type=float, metavar='W')
parser.add_argument('--noise_sd', default=0.0, type=float,
                    help="standard deviation of Gaussian noise for data augmentation")
parser.add_argument('--print-freq', default=10, type=int)
parser.add_argument('--grad_clip', default=1.0, type=float)
parser.add_argument('--gpu', action='store_true', default=False,
                    help='Attempt to use GPU (auto-tests ops first)')
parser.add_argument('--clear-cache', action='store_true', default=False,
                    help='Clear Jittor JIT cache before starting')

args = parser.parse_args()

if args.clear_cache:
    cache_dir = os.path.expanduser("~/.cache/jittor")
    if os.path.exists(cache_dir):
        print(f"Clearing Jittor cache: {cache_dir}")
        shutil.rmtree(cache_dir)

import jittor as jt
from jittor import nn


def test_jittor_ops():
    try:
        x = jt.array(np.array([0.0, 1.0, 2.0], dtype=np.float32))
        r = jt.exp(x).numpy()
        if not np.allclose(r, [1.0, 2.71828, 7.38906], atol=0.01):
            return False
        m = jt.array(np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32))
        r = m.sum(dim=1).numpy()
        if not np.allclose(r, [6.0, 15.0], atol=0.01):
            return False
        logits = jt.array(np.array([[2.0, 1.0, 0.1]], dtype=np.float32))
        target = jt.array(np.array([0], dtype=np.int32))
        loss = nn.CrossEntropyLoss()(logits, target).item()
        if loss < 0.1 or loss > 5.0:
            return False
        return True
    except:
        return False


use_cuda = False
if args.gpu:
    jt.flags.use_cuda = 1
    print("Testing GPU ops...")
    if test_jittor_ops():
        use_cuda = True
        print("GPU ops OK, using GPU.")
    else:
        print("GPU ops broken, falling back to CPU.")
        jt.flags.use_cuda = 0

if not use_cuda:
    jt.flags.use_cuda = 0
    print("Using CPU mode.")

from datasets import get_dataset, get_num_classes
from architectures import get_architecture
from train_utils import AverageMeter, accuracy_numpy, init_logfile, log


def adjust_learning_rate(optimizer, epoch, initial_lr, step_size, gamma):
    lr = initial_lr * (gamma ** (epoch // step_size))
    optimizer.lr = lr
    return lr


def clip_grad_norm(optimizer, model, max_norm):
    if max_norm <= 0:
        return 0.0
    total_norm_sq = 0.0
    grads = []
    for p in model.parameters():
        g = p.opt_grad(optimizer)
        if g is not None:
            grads.append(g)
            total_norm_sq += (g * g).sum().item()
    total_norm = total_norm_sq ** 0.5
    if total_norm > max_norm:
        clip_coef = max_norm / (total_norm + 1e-6)
        for g in grads:
            g.update(g * clip_coef)
    return total_norm


def main():
    os.makedirs(args.outdir, exist_ok=True)

    num_classes = get_num_classes(args.dataset)
    train_loader = get_dataset(args.dataset, 'train', batch_size=args.batch)
    test_loader = get_dataset(args.dataset, 'test', batch_size=args.batch)

    model = get_architecture(args.arch, args.dataset)

    criterion = nn.CrossEntropyLoss()
    optimizer = nn.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay
    )

    logfilename = os.path.join(args.outdir, 'log.txt')
    init_logfile(logfilename, "epoch\ttime\ttrain_loss\ttrain_acc\ttest_loss\ttest_acc")

    print("\n=== Sanity Check ===")
    sanity_check(train_loader, model, criterion, num_classes)
    print("=== Sanity Check Done ===\n")

    best_test_acc = 0.0

    for epoch in range(args.epochs):
        before = time.time()
        current_lr = adjust_learning_rate(optimizer, epoch, args.lr, args.lr_step_size, args.gamma)
        print(f'\nEpoch {epoch}: lr = {current_lr:.6f}')

        train_loss, train_acc = train(
            train_loader, model, criterion, optimizer,
            epoch, args.noise_sd, args.grad_clip, args.print_freq
        )

        test_loss, test_acc = test(
            test_loader, model, criterion, epoch, args.print_freq
        )

        after = time.time()
        elapsed = after - before
        log(logfilename, f"{epoch}\t{elapsed:.3f}\t{train_loss:.4f}\t"
                         f"{train_acc:.2f}\t{test_loss:.4f}\t{test_acc:.2f}")

        print(f'Epoch {epoch} done in {elapsed:.1f}s | '
              f'Train: loss={train_loss:.4f} acc={train_acc:.2f}% | '
              f'Test: loss={test_loss:.4f} acc={test_acc:.2f}%')

        # ============================================================
        # Save checkpoint (compatible with certify.py)
        # ============================================================
        checkpoint = {
            "epoch": epoch,
            "arch": args.arch,
            "state_dict": model.state_dict(),
            "dataset": args.dataset,
            "noise_sd": args.noise_sd,
            "test_acc": test_acc,
        }

        # Always save latest
        jt.save(checkpoint, os.path.join(args.outdir, 'checkpoint.pth.tar'))

        # Save best
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            jt.save(checkpoint, os.path.join(args.outdir, 'best.pth.tar'))
            print(f'  New best test acc: {test_acc:.2f}%')

        # Periodic save
        if (epoch + 1) % 10 == 0:
            jt.save(checkpoint, os.path.join(args.outdir, f'checkpoint_epoch{epoch}.pth.tar'))


def sanity_check(loader, model, criterion, num_classes):
    model.eval()
    for inputs, targets in loader:
        inputs_np = inputs.numpy()
        targets_np = targets.numpy()

        print(f"  Data: shape={list(inputs.shape)}, range=[{inputs_np.min():.4f},{inputs_np.max():.4f}], "
              f"std={inputs_np.std():.4f}, unique={len(np.unique(inputs_np))}")
        print(f"  Targets: {targets_np[:10]}")

        if inputs_np.std() < 0.01:
            raise RuntimeError("Data has near-zero variance!")

        with jt.no_grad():
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        outputs_np = outputs.numpy()
        loss_val = loss.item()

        print(f"  Model output: shape={list(outputs.shape)}, "
              f"range=[{outputs_np.min():.4f},{outputs_np.max():.4f}], std={outputs_np.std():.4f}")

        # Numpy CE reference
        max_l = outputs_np.max(axis=1, keepdims=True)
        shifted = outputs_np - max_l
        lse = np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        log_probs = shifted - lse
        loss_ref = -np.mean([log_probs[i, targets_np[i]] for i in range(len(targets_np))])

        print(f"  Loss (Jittor): {loss_val:.4f}, Loss (numpy): {loss_ref:.4f}")

        if abs(loss_val - loss_ref) < 0.05:
            print(f"  Loss OK (delta={abs(loss_val - loss_ref):.6f})")
        else:
            raise RuntimeError(
                f"Loss mismatch! Jittor={loss_val:.6f} vs numpy={loss_ref:.6f}. "
                f"Jittor ops broken. Try without --gpu."
            )

        acc1, acc5 = accuracy_numpy(outputs, targets, topk=(1, 5))
        print(f"  Acc@1={acc1:.2f}%, Acc@5={acc5:.2f}%")
        break
    model.train()


def train(loader, model, criterion, optimizer, epoch, noise_sd, grad_clip, print_freq):
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    model.train()
    end = time.time()

    for i, (inputs, targets) in enumerate(loader):
        data_time.update(time.time() - end)

        if noise_sd > 0:
            inputs = inputs + jt.randn(inputs.shape) * noise_sd

        outputs = model(inputs)
        loss = criterion(outputs, targets)

        loss_value = loss.item()
        if loss_value != loss_value:
            print(f"  WARNING: NaN loss at iter {i}, skipping")
            jt.sync_all()
            continue

        acc1, acc5 = accuracy_numpy(outputs, targets, topk=(1, 5))

        bsz = inputs.shape[0]
        losses.update(loss_value, bsz)
        top1.update(acc1, bsz)
        top5.update(acc5, bsz)

        optimizer.zero_grad()
        optimizer.backward(loss)

        if grad_clip > 0:
            clip_grad_norm(optimizer, model, grad_clip)

        optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()

        if i % print_freq == 0:
            print(f'Epoch: [{epoch}][{i}/{len(loader)}]\t'
                  f'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  f'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                  f'Loss {losses.val:.4f} ({losses.avg:.4f})\t'
                  f'Acc@1 {top1.val:.2f} ({top1.avg:.2f})\t'
                  f'Acc@5 {top5.val:.2f} ({top5.avg:.2f})')

    return losses.avg, top1.avg


def test(loader, model, criterion, epoch, print_freq):
    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    model.eval()
    end = time.time()

    with jt.no_grad():
        for i, (inputs, targets) in enumerate(loader):
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            acc1, acc5 = accuracy_numpy(outputs, targets, topk=(1, 5))

            bsz = inputs.shape[0]
            losses.update(loss.item(), bsz)
            top1.update(acc1, bsz)
            top5.update(acc5, bsz)

            batch_time.update(time.time() - end)
            end = time.time()

            if i % print_freq == 0:
                print(f'Test: [{i}/{len(loader)}]\t'
                      f'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                      f'Loss {losses.val:.4f} ({losses.avg:.4f})\t'
                      f'Acc@1 {top1.val:.2f} ({top1.avg:.2f})\t'
                      f'Acc@5 {top5.val:.2f} ({top5.avg:.2f})')

    print(f' * Test Acc@1 {top1.avg:.2f}  Acc@5 {top5.avg:.2f}')
    return losses.avg, top1.avg


if __name__ == "__main__":
    main()
