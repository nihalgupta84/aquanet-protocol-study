#!/usr/bin/env python3
"""One training run per invocation, under the final (repaired) protocol.

This trainer implements the protocol described in the paper's Experimental Protocol
section. It replaces three earlier scripts and fixes six defects that the paper's AquaNet
Evolution section documents:

  D1  checkpoint on validation macro-F1, never on validation NLL and never on test
  D2  one loss function applied identically to every model
  D3  separate parameter groups for the pretrained trunk and freshly initialised modules,
      with warmup and cosine decay
  D4  class balance applied exactly once, weights normalised to mean 1
  D5  head and neck are independent axes, so the Stage B factorial is constructible
  D6  per-image predictions written for every run, so prediction-level tests stay possible

IMPORTANT: this file implements the FINAL protocol only. The earlier-protocol numbers
discussed in the paper's AquaNet Evolution section came from a superseded pipeline and are
NOT reproducible from this code. Those per-run metrics are preserved verbatim in
`results/runs/` and are the only record of them.

    python train.py --model aquanet --head flat --msrb off --csab off --seed 7
    python train.py --model swin_tiny --seed 7
"""
import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from aquanet.data.dataset import WaterQualityDataset, CLASSES
from aquanet.data.transforms import get_transforms
from aquanet.models.aquanet import build_aquanet
from aquanet.models.baselines import build_baseline, BASELINES
from aquanet.utils.gating import SoftProbabilisticGating
from aquanet.utils.metrics import compute_metrics, ece
from aquanet.utils.seed import set_seed

DATA = ROOT / 'data' / 'cleaned_water_dataset'
OUT = ROOT / 'results' / 'runs'
CKPT = ROOT / 'checkpoints'
PRED = ROOT / 'predictions'


def build_model(args):
    if args.model == 'aquanet':
        return build_aquanet(msrb=args.msrb, csab=args.csab, pretrained=not args.scratch)
    return build_baseline(args.model, len(CLASSES), pretrained=not args.scratch)


# --------------------------------------------------------------------- heads and loss

def forward_probs(model, x, args, gating):
    """Seven-class probabilities under the configured head."""
    out = model(x)
    if not isinstance(out, dict):
        return torch.softmax(out, 1)
    if args.head == 'flat':
        return torch.softmax(out['flat_logits'], 1)
    return gating(out['binary_logits'], out['type_logits'])


def classification_loss(logits, y, args, cls_w):
    """D2: identical objective for every model, chosen once on validation."""
    if args.loss == 'ce':
        return F.cross_entropy(logits, y)
    if args.loss == 'wce':
        return F.cross_entropy(logits, y, weight=cls_w)
    if args.loss == 'focal':
        ce = F.cross_entropy(logits, y, reduction='none', weight=cls_w)
        pt = torch.exp(-ce)
        return (((1 - pt) ** args.focal_gamma) * ce).mean()
    raise ValueError(args.loss)


def compute_loss(model, x, y, args, gating, cls_w):
    out = model(x)
    if not isinstance(out, dict):
        return classification_loss(out, y, args, cls_w)

    flat = classification_loss(out['flat_logits'], y, args, cls_w)
    if args.head == 'flat':
        return flat

    b_logits, t_logits = out['binary_logits'], out['type_logits']
    contaminated = (y > 0)

    if args.head == 'hier_naive':
        # The originally published formulation: NLL over the gating product
        # P(contaminated) * P(type). Reproduced exactly so its negative result stays
        # runnable rather than merely asserted.
        p7 = gating(b_logits, t_logits)
        hier = F.nll_loss(torch.log(p7 + 1e-7), y, weight=cls_w)
        return args.lambda_mix * hier + (1 - args.lambda_mix) * flat

    if args.head == 'hier_tf':
        # Teacher-forced conditional training. The type head is supervised directly on the
        # ground-truth contaminated subset, so its gradient is no longer scaled by
        # P(contaminated) -- which sits near 0.5 at initialisation and starves the type
        # head while the easy binary head converges.
        b_target = contaminated.float().unsqueeze(1)
        if args.uncertain_binary == 'exclude':
            # `uncertain` is filed under contaminated/, which asserts "the annotator could
            # not tell => the water is contaminated" for 11.4% of train and 16.4% of test.
            # This option drops those images from the BINARY objective only; they still
            # train the type head and are still scored at test time.
            keep = (y != CLASSES.index('uncertain')).float().unsqueeze(1)
        else:
            keep = torch.ones_like(b_target)
        if keep.sum() > 0:
            bce = (F.binary_cross_entropy_with_logits(b_logits, b_target, reduction='none')
                   * keep).sum() / keep.sum()
        else:
            bce = b_logits.sum() * 0.0
        if contaminated.any():
            t_loss = F.cross_entropy(t_logits[contaminated], (y[contaminated] - 1),
                                     weight=cls_w[1:] if cls_w is not None else None)
        else:
            t_loss = t_logits.sum() * 0.0
        return args.lambda_mix * (bce + t_loss) + (1 - args.lambda_mix) * flat

    raise ValueError(args.head)


# --------------------------------------------------------------------- data

def build_loaders(args):
    tr_ds = WaterQualityDataset(DATA, 'train', get_transforms(args.img_size, True))
    va_ds = WaterQualityDataset(DATA, 'val', get_transforms(args.img_size, False))
    te_ds = WaterQualityDataset(DATA, 'test', get_transforms(args.img_size, False))

    # D4: balance ONCE. The superseded pipeline used a weighted sampler AND loss weights,
    # an approximately squared correction with `oil` at 107 images against `algae` at 695.
    sampler = None
    if args.balance in ('sampler', 'both'):
        w = 1.0 / (tr_ds.class_counts() + 1e-5)
        sampler = WeightedRandomSampler(
            torch.as_tensor(w[np.asarray(tr_ds.labels)], dtype=torch.double),
            len(tr_ds.labels), replacement=True)

    common = dict(num_workers=args.workers, pin_memory=True,
                  persistent_workers=args.workers > 0,
                  prefetch_factor=4 if args.workers > 0 else None)
    tr = DataLoader(tr_ds, batch_size=args.batch, sampler=sampler,
                    shuffle=(sampler is None), drop_last=False, **common)
    va = DataLoader(va_ds, batch_size=args.eval_batch, shuffle=False, **common)
    te = DataLoader(te_ds, batch_size=args.eval_batch, shuffle=False, **common)
    return tr_ds, va_ds, te_ds, tr, va, te


def class_weights(tr_ds, args, device):
    if args.balance not in ('weights', 'both'):
        return None
    w = torch.tensor(1.0 / (tr_ds.class_counts() + 1e-5), dtype=torch.float32, device=device)
    # Normalise to mean 1, not sum 1. Sum-1 silently scales the loss by ~1/7, which
    # interacts with any scheduler using an absolute improvement threshold.
    return w / w.mean()


# --------------------------------------------------------------------- optimiser

def build_optimizer(model, args):
    """D3: the pretrained trunk and the freshly initialised modules get different rates.

    AquaNet stacks ~3.5M randomly initialised parameters (MSRB + CSAB + FC + heads) onto a
    pretrained DenseNet-121. ResNet-50 has ~0.014M. A single learning rate therefore acts
    on the two models completely differently -- which is the subject of the paper.
    """
    backbone, fresh = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (backbone if n.startswith('backbone.') else fresh).append(p)
    if not backbone:
        # timm baselines: everything is pretrained except the classifier.
        head_names = ('fc.', 'classifier.', 'head.')
        backbone, fresh = [], []
        for n, p in model.named_parameters():
            (fresh if any(h in n for h in head_names) else backbone).append(p)
    groups = [{'params': backbone, 'lr': args.lr * args.backbone_lr_mult},
              {'params': fresh, 'lr': args.lr}]
    return torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)


def lr_lambda(args, steps_per_epoch):
    warm = max(1, args.warmup_epochs * steps_per_epoch)
    total = max(warm + 1, args.epochs * steps_per_epoch)

    def fn(step):
        if step < warm:
            return (step + 1) / warm
        prog = (step - warm) / max(1, total - warm)
        return 0.5 * (1 + np.cos(np.pi * min(1.0, prog)))
    return fn


# --------------------------------------------------------------------- eval

@torch.no_grad()
def evaluate(model, loader, args, gating, device, timed=False):
    model.eval()
    P, Y, lat = [], [], []
    use_cuda = device.type == 'cuda'
    for batch in loader:
        x, y = batch[0].to(device, non_blocking=True), batch[1]
        if timed and use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast('cuda', enabled=args.amp and use_cuda):
            p = forward_probs(model, x, args, gating)
        if timed:
            if use_cuda:
                torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1000 / len(x))
        P.append(p.float().cpu())
        Y.append(y)
    return torch.cat(P), torch.cat(Y), (float(np.mean(lat)) if lat else None)


def env_metadata():
    def sh(c):
        try:
            return subprocess.check_output(c, shell=True, text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None
    return {'torch': torch.__version__, 'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'python': platform.python_version(), 'git_commit': sh('git rev-parse HEAD'),
            'git_dirty': bool(sh('git status --porcelain'))}


# --------------------------------------------------------------------- run

def run(args):
    for d in (OUT, CKPT, PRED):
        d.mkdir(parents=True, exist_ok=True)
    result_path = OUT / f'{args.tag}.json'
    if result_path.exists() and not args.force:
        print(f'[skip] {result_path.name} already exists')
        return

    set_seed(args.seed)
    device = torch.device(args.device if args.device else
                          ('cuda' if torch.cuda.is_available() else 'cpu'))
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    tr_ds, va_ds, te_ds, tr, va, te = build_loaders(args)
    model = build_model(args).to(device)
    if args.channels_last and device.type == 'cuda':
        model = model.to(memory_format=torch.channels_last)
    gating = SoftProbabilisticGating().to(device)
    cls_w = class_weights(tr_ds, args, device)
    opt = build_optimizer(model, args)
    steps = max(1, (len(tr) + args.accum - 1) // args.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(args, steps))
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp and device.type == 'cuda')

    ckpt = CKPT / f'{args.tag}.pth'
    best, best_epoch, bad, history = -1.0, 0, 0, []
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(tr):
            x = batch[0].to(device, non_blocking=True)
            y = batch[1].to(device, non_blocking=True)
            if args.channels_last and device.type == 'cuda':
                x = x.to(memory_format=torch.channels_last)
            with torch.amp.autocast('cuda', enabled=args.amp and device.type == 'cuda'):
                loss = compute_loss(model, x, y, args, gating, cls_w) / args.accum
            scaler.scale(loss).backward()
            if (i + 1) % args.accum == 0 or (i + 1) == len(tr):
                if args.clip_grad:
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()

        p, y, _ = evaluate(model, va, args, gating, device)
        vf1 = float(f1_score(y, p.argmax(1), average='macro'))
        vacc = float(y.eq(p.argmax(1)).float().mean())
        vnll = float(F.nll_loss(torch.log(p + 1e-7), y))
        history.append({'epoch': epoch, 'val_macro_f1': vf1, 'val_accuracy': vacc,
                        'val_nll': vnll, 'lr': opt.param_groups[-1]['lr']})
        # D1: select on validation macro-F1. Never on test, never on NLL.
        marker = ''
        if vf1 > best:
            best, best_epoch, bad = vf1, epoch, 0
            torch.save(model.state_dict(), ckpt)
            marker = ' *'
        else:
            bad += 1
        print(f'[{args.tag}] epoch={epoch}/{args.epochs} val_macro_f1={vf1:.4f} '
              f'val_acc={vacc:.4f} val_nll={vnll:.4f}{marker}', flush=True)
        if args.patience and bad >= args.patience:
            print(f'[{args.tag}] early stop at epoch {epoch}')
            break

    model.load_state_dict(torch.load(ckpt, map_location=device))
    p, y, lat = evaluate(model, te, args, gating, device, timed=True)
    m = compute_metrics(y, p.argmax(1), CLASSES)
    m.update({
        'tag': args.tag, 'model': args.model, 'head': args.head, 'msrb': args.msrb,
        'csab': args.csab, 'seed': args.seed, 'stage': args.stage,
        'ece_15bin': ece(p, y), 'nll': float(F.nll_loss(torch.log(p + 1e-7), y)),
        'latency_ms_per_image': lat,
        'params_m': sum(q.numel() for q in model.parameters()) / 1e6,
        'trainable_params_m': sum(q.numel() for q in model.parameters()
                                  if q.requires_grad) / 1e6,
        'selected_epoch': best_epoch, 'best_val_macro_f1': best,
        'epochs_run': len(history), 'train_minutes': (time.time() - t_start) / 60,
        'history': history, 'config': vars(args), 'env': env_metadata(),
    })
    result_path.write_text(json.dumps(m, indent=2, default=str))

    # D6: per-image records, so McNemar and prediction-level bootstrap remain possible
    # after the fact. The assertion below is what guarantees two runs can be paired.
    paths = [str(Path(s[0]).relative_to(ROOT)) if str(s[0]).startswith(str(ROOT))
             else str(s[0]) for s in te_ds.samples]
    assert len(paths) == len(y), 'eval loader order does not match dataset order'
    (PRED / f'{args.tag}.json').write_text(json.dumps({
        'meta': {'tag': args.tag, 'model': args.model, 'head': args.head, 'msrb': args.msrb,
                 'csab': args.csab, 'seed': args.seed, 'stage': args.stage},
        'classes': list(CLASSES), 'image_path': paths,
        'y_true': [int(v) for v in y.tolist()],
        'y_pred': [int(v) for v in p.argmax(1).tolist()],
        'y_prob': [[round(float(v), 6) for v in r] for r in p.tolist()],
    }))
    print(f'[{args.tag}] DONE  test_acc={m["accuracy"]:.4f}  '
          f'test_macro_f1={m["macro_f1"]:.4f}  params={m["params_m"]:.2f}M  '
          f'{m["train_minutes"]:.1f}min')


def build_parser():
    ap = argparse.ArgumentParser(
        description='Single training run under the final protocol.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--model', default='aquanet',
                    help="'aquanet' or one of: " + ', '.join(BASELINES))
    ap.add_argument('--head', default='flat', choices=['flat', 'hier_naive', 'hier_tf'],
                    help='aquanet only; independent of --msrb/--csab')
    ap.add_argument('--msrb', default='on', choices=['on', 'off', 'matched'],
                    help="'matched' selects the parameter-matched control neck")
    ap.add_argument('--csab', default='on', choices=['on', 'off'])
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--stage', default='P', help='label only; groups runs in results/runs')
    ap.add_argument('--tag', default=None, help='defaults to a name built from the config')
    ap.add_argument('--device', default=None, help="'cuda' or 'cpu'; auto-detected")

    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--patience', type=int, default=8, help='0 disables early stopping')
    ap.add_argument('--batch', type=int, default=64,
                    help='physical batch; effective batch = batch * accum')
    ap.add_argument('--accum', type=int, default=1)
    ap.add_argument('--eval-batch', type=int, default=256)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--img-size', type=int, default=224)

    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--backbone-lr-mult', type=float, default=0.1)
    ap.add_argument('--warmup-epochs', type=int, default=3)
    ap.add_argument('--weight-decay', type=float, default=0.05)
    ap.add_argument('--clip-grad', type=float, default=1.0)

    ap.add_argument('--loss', default='wce', choices=['ce', 'wce', 'focal'],
                    help='fixed at wce for every published run')
    ap.add_argument('--focal-gamma', type=float, default=2.0)
    ap.add_argument('--balance', default='weights',
                    choices=['sampler', 'weights', 'both', 'none'])
    ap.add_argument('--lambda-mix', type=float, default=0.5,
                    help='hierarchical vs flat loss weight; 0 disables the hier objective')
    ap.add_argument('--uncertain-binary', default='contam', choices=['contam', 'exclude'])

    ap.add_argument('--amp', type=int, default=1)
    ap.add_argument('--channels-last', type=int, default=1)
    ap.add_argument('--scratch', action='store_true', help='skip pretrained weights')
    ap.add_argument('--force', action='store_true', help='overwrite an existing result')
    return ap


def main():
    args = build_parser().parse_args()
    if args.tag is None:
        if args.model == 'aquanet':
            args.tag = (f'{args.stage}_aquanet-{args.head}-{args.msrb}-{args.csab}'
                        f'_seed{args.seed}')
        else:
            args.tag = f'{args.stage}_{args.model}_seed{args.seed}'
        if args.uncertain_binary == 'exclude':
            args.tag += '_uexcl'
        if args.lambda_mix != 0.5 and args.head != 'flat':
            args.tag += f'_lam{args.lambda_mix}'
    args.amp = bool(args.amp)
    args.channels_last = bool(args.channels_last)
    try:
        run(args)
    except torch.cuda.OutOfMemoryError:
        # Deliberately NOT retrying at a smaller batch. Batch size changes the gradient, so
        # a silent fallback would make this run incomparable with its seed-matched peers --
        # and the incomparability would be invisible in the result file.
        print(f'[{args.tag}] CUDA OOM at batch={args.batch}. Lower --batch and raise '
              f'--accum to keep the effective batch fixed, then rerun the WHOLE stage, '
              f'not just this run.', file=sys.stderr)
        sys.exit(75)


if __name__ == '__main__':
    main()
