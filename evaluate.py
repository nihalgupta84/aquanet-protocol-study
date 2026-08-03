#!/usr/bin/env python3
"""Every post-training evaluation, one entry point.

Replaces three separate scripts. All tasks are inference-only except `adapt`, which
fine-tunes on D2 by design.

  calibration  ECE, NLL, Brier, reliability bins, temperature fitted on VALIDATION only
  abstention   risk-coverage, AURC, accuracy at fixed coverage
  binary       clean vs contaminated sensitivity, specificity, false-clean rate, AUROC
  corruptions  nine corruptions x five severities, generated from the existing test images
  complexity   parameters, GFLOPs (only if fvcore is installed), latency, peak memory
  zeroshot     D1-trained models evaluated on D3 with no adaptation
  adapt        fine-tune the validation-selected model on a fraction of D2, test on D3
  gradcam      Grad-CAM and Grad-CAM++ heatmaps from true gradients
  deletion     deletion/insertion AUC -- the quantitative faithfulness check

The corruption sweep doubles as an acquisition-artefact control: JPEG re-encoding and
rescaling destroy resolution and quantisation-table signatures, so graceful degradation
under corruption is evidence a model is not leaning on them.

    python evaluate.py --task calibration --stage P
    python evaluate.py --task adapt --fraction 50 --seed 7
"""
import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import f1_score, accuracy_score
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from aquanet.data.dataset import WaterQualityDataset, CLASSES
from aquanet.data.transforms import get_transforms, MEAN, STD
from aquanet.models.aquanet import build_aquanet
from aquanet.models.baselines import build_baseline
from aquanet.utils.gating import SoftProbabilisticGating
from aquanet.utils.metrics import (ece_bins, temperature_scale, risk_coverage,
                                   binary_metrics)
from aquanet.utils.seed import set_seed

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA = ROOT / 'data' / 'cleaned_water_dataset'
D2 = ROOT / 'data' / 'cleaned_scrapper_finetune'
D3 = ROOT / 'data' / 'cleaned_scrapper_unseen_test'
RESULTS = ROOT / 'results'
RUNS = RESULTS / 'runs'
CKPT = ROOT / 'checkpoints'
PRED = ROOT / 'predictions'
FIGS = ROOT / 'figures' / 'gradcam'
UNCERTAIN = CLASSES.index('uncertain')
RNG = np.random.default_rng(20260731)


# ------------------------------------------------------------------ checkpoints

def build_from_config(cfg):
    """Rebuild the exact architecture a run used, from its own saved config."""
    if cfg['model'] == 'aquanet':
        return build_aquanet(msrb=cfg['msrb'], csab=cfg['csab'], pretrained=False), cfg['head']
    return build_baseline(cfg['model'], len(CLASSES), pretrained=False), 'flat'


def load_checkpoint_models(stage=None, limit=None):
    """{tag: (model_on_device, head)} for every run that still has a checkpoint.

    `--stage` matters. Stage P is the tuned five-seed finalist set and the only thing the
    paper reports. Evaluating every stage also sweeps screening checkpoints trained under
    the shared-hyperparameter protocol, which would pool deliberately mistuned runs into
    tables meant to describe the tuned finalists.
    """
    out = {}
    for res in sorted(RUNS.glob('*.json')):
        try:
            r = json.loads(res.read_text())
        except json.JSONDecodeError:
            continue
        if 'config' not in r or 'tag' not in r:
            continue
        if stage and r.get('stage') != stage:
            continue
        ck = CKPT / f"{r['tag']}.pth"
        if not ck.exists():
            print(f"  [!] {r['tag']}: checkpoint missing, skipped")
            continue
        model, head = build_from_config(r['config'])
        model.load_state_dict(torch.load(ck, map_location='cpu'))
        out[r['tag']] = (model.to(DEVICE).eval(), head)
        if limit and len(out) >= limit:
            break
    if not out:
        print('  [!] no checkpoints found. Checkpoints are NOT shipped with this repository '
              '(they are large and they encode the training images). Run train.py first, or '
              'use the tasks that read predictions/ instead: abstention, binary.')
    return out


def free(model):
    del model
    if DEVICE.type == 'cuda':
        torch.cuda.empty_cache()


@torch.no_grad()
def infer(model, loader, head, gating):
    model.eval()
    P, Y = [], []
    for batch in loader:
        out = model(batch[0].to(DEVICE, non_blocking=True))
        if isinstance(out, dict):
            p = (torch.softmax(out['flat_logits'], 1) if head == 'flat'
                 else gating(out['binary_logits'], out['type_logits']))
        else:
            p = torch.softmax(out, 1)
        P.append(p.float().cpu())
        Y.append(batch[1])
    return torch.cat(P), torch.cat(Y)


def from_saved_predictions(stage=None):
    """Abstention and binary metrics need only stored probabilities -- no GPU pass.

    These two tasks therefore work in a clone of this repository with no checkpoints and
    no images, which is most of the point of shipping predictions/.
    """
    for p in sorted(PRED.glob('*.json')):
        r = json.loads(p.read_text())
        if stage and r['meta'].get('stage') != stage:
            continue
        yield r['meta']['tag'], torch.tensor(r['y_prob']), torch.tensor(r['y_true'])


def write(name, payload):
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / name).write_text(json.dumps(payload, indent=2))
    print(f'  written: results/{name}')


# ------------------------------------------------------------------ corruptions

def c_jpeg(im, s):
    buf = io.BytesIO()
    im.save(buf, 'JPEG', quality=[50, 35, 25, 15, 8][s - 1])
    buf.seek(0)
    return Image.open(buf).convert('RGB')


def c_blur(im, s):
    return im.filter(ImageFilter.GaussianBlur([0.7, 1.4, 2.2, 3.2, 4.5][s - 1]))


def c_motion_blur(im, s):
    from scipy.ndimage import convolve
    k = [3, 5, 7, 9, 13][s - 1]
    a = np.asarray(im).astype(np.float32)
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1.0 / k
    return Image.fromarray(np.stack([convolve(a[..., c], ker, mode='reflect')
                                     for c in range(3)], -1).clip(0, 255).astype(np.uint8))


def c_brightness(im, s):
    return ImageEnhance.Brightness(im).enhance([1.25, 1.45, 1.7, 2.0, 2.4][s - 1])


def c_contrast(im, s):
    return ImageEnhance.Contrast(im).enhance([0.75, 0.6, 0.45, 0.3, 0.2][s - 1])


def c_gauss_noise(im, s):
    a = np.asarray(im).astype(np.float32)
    a += np.random.default_rng(0).normal(0, [6, 12, 20, 30, 45][s - 1], a.shape)
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def c_color_temp(im, s):
    a = np.asarray(im).astype(np.float32)
    f = [0.06, 0.12, 0.18, 0.26, 0.35][s - 1]
    a[..., 0] *= 1 + f
    a[..., 2] *= 1 - f
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def c_downscale(im, s):
    f = [1.5, 2, 3, 4, 6][s - 1]
    w, h = im.size
    return im.resize((max(8, int(w / f)), max(8, int(h / f))), Image.BILINEAR) \
             .resize((w, h), Image.BILINEAR)


def c_occlusion(im, s):
    a = np.asarray(im).copy()
    h, w = a.shape[:2]
    frac = [0.05, 0.1, 0.17, 0.25, 0.35][s - 1]
    bh, bw = int(h * frac ** 0.5), int(w * frac ** 0.5)
    rng = np.random.default_rng(0)
    y, x = rng.integers(0, max(1, h - bh)), rng.integers(0, max(1, w - bw))
    a[y:y + bh, x:x + bw] = 0
    return Image.fromarray(a)


CORRUPTION_FNS = {'jpeg': c_jpeg, 'blur': c_blur, 'motion_blur': c_motion_blur,
                  'brightness': c_brightness, 'contrast': c_contrast,
                  'gauss_noise': c_gauss_noise, 'color_temp': c_color_temp,
                  'downscale': c_downscale, 'occlusion': c_occlusion}


class CorruptedTestSet(Dataset):
    """The existing test images with one corruption applied. No new data is introduced."""

    def __init__(self, base, corruption=None, severity=0, img_size=224):
        self.samples = base.samples
        self.fn = CORRUPTION_FNS[corruption] if corruption else None
        self.severity = severity
        self.tf = transforms.Compose([transforms.Resize((img_size, img_size)),
                                      transforms.ToTensor(),
                                      transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, y = self.samples[i]
        im = Image.open(path).convert('RGB')
        if self.fn:
            im = self.fn(im, self.severity)
        return self.tf(im), y


# ------------------------------------------------------------------ Grad-CAM

def target_layer(model):
    """Last spatial feature map before pooling."""
    if hasattr(model, 'csab'):
        return model.csab if not isinstance(model.csab, torch.nn.Identity) else model.msrb
    return [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)][-1]


class CAM:
    """Grad-CAM / Grad-CAM++ from true gradients w.r.t. the target logit.

    Averaged feature activations are NOT Grad-CAM and must never be labelled as such.
    """

    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(lambda m, i, o: setattr(self, 'acts', o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, 'grads', go[0]))

    def _logits(self, x):
        out = self.model(x)
        return out['flat_logits'] if isinstance(out, dict) else out

    def __call__(self, x, cls=None, plusplus=False):
        self.model.zero_grad(set_to_none=True)
        logits = self._logits(x)
        if cls is None:
            cls = logits.argmax(1)
        logits.gather(1, cls.view(-1, 1)).sum().backward()
        a, g = self.acts, self.grads
        if plusplus:
            g2, g3 = g ** 2, g ** 3
            denom = 2 * g2 + (a * g3).sum((2, 3), keepdim=True)
            alpha = g2 / torch.where(denom != 0, denom, torch.ones_like(denom))
            w = (alpha * F.relu(g)).sum((2, 3), keepdim=True)
        else:
            w = g.mean((2, 3), keepdim=True)
        cam = F.relu((w * a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode='bilinear', align_corners=False)
        flat = cam.flatten(1)
        lo = flat.min(1, keepdim=True).values.view(-1, 1, 1, 1)
        hi = flat.max(1, keepdim=True).values.view(-1, 1, 1, 1)
        return ((cam - lo) / (hi - lo + 1e-8)).squeeze(1).detach()


# ------------------------------------------------------------------ tasks

def task_calibration(args):
    models = load_checkpoint_models(args.stage)
    vl = DataLoader(WaterQualityDataset(DATA, 'val', get_transforms(224, False)),
                    batch_size=args.batch, num_workers=args.workers)
    tl = DataLoader(WaterQualityDataset(DATA, 'test', get_transforms(224, False)),
                    batch_size=args.batch, num_workers=args.workers)
    gating = SoftProbabilisticGating().to(DEVICE)
    out = {}
    for tag, (model, head) in models.items():
        pv, yv = infer(model, vl, head, gating)
        pt, yt = infer(model, tl, head, gating)
        T = temperature_scale(torch.log(pv + 1e-9), yv)      # validation only
        pt_cal = torch.softmax(torch.log(pt + 1e-9) / T, 1)
        e_raw, bins_raw = ece_bins(pt, yt)
        e_cal, bins_cal = ece_bins(pt_cal, yt)
        onehot = F.one_hot(yt, len(CLASSES)).float()
        out[tag] = {
            'temperature_fitted_on_val': T, 'ece_raw': e_raw, 'ece_calibrated': e_cal,
            'nll_raw': float(F.nll_loss(torch.log(pt + 1e-9), yt)),
            'nll_calibrated': float(F.nll_loss(torch.log(pt_cal + 1e-9), yt)),
            'brier_raw': float(((pt - onehot) ** 2).sum(1).mean()),
            'brier_calibrated': float(((pt_cal - onehot) ** 2).sum(1).mean()),
            'reliability_raw': bins_raw, 'reliability_calibrated': bins_cal,
        }
        print(f'  {tag:50} T={T:.3f}  ECE {e_raw:.4f} -> {e_cal:.4f}')
        free(model)
    write('calibration.json', out)


def task_abstention(args):
    out = {}
    for tag, prob, y in from_saved_predictions(args.stage):
        rc = risk_coverage(prob, y)
        is_unc = (y == UNCERTAIN)
        conf = prob.max(1).values
        thr = torch.quantile(conf, 0.2)
        rejected = conf <= thr
        out[tag] = {**rc,
                    'uncertain_reject_precision':
                        float((rejected & is_unc).sum() / max(1, rejected.sum())),
                    'uncertain_reject_recall':
                        float((rejected & is_unc).sum() / max(1, is_unc.sum())),
                    'reject_threshold_at_20pct_coverage_drop': float(thr)}
        print(f"  {tag:50} AURC={rc['aurc']:.4f} acc@90={rc['acc@cov90']:.4f}")
    write('abstention.json', out)


def task_binary(args):
    out = {}
    for tag, prob, y in from_saved_predictions(args.stage):
        out[tag] = binary_metrics(prob, y)
        m = out[tag]
        print(f"  {tag:50} false-clean={m['false_clean_rate']:.4f} "
              f"sens={m['sensitivity_contaminated']:.4f} spec={m['specificity_clean']:.4f}")
    write('binary.json', out)


def task_corruptions(args):
    models = load_checkpoint_models(args.stage)
    base = WaterQualityDataset(DATA, 'test', get_transforms(224, False))
    gating = SoftProbabilisticGating().to(DEVICE)
    corruptions = args.corruptions.split()
    severities = [int(s) for s in args.severities.split()]
    out = {}
    for tag, (model, head) in models.items():
        clean = DataLoader(CorruptedTestSet(base), batch_size=args.batch,
                           num_workers=args.workers)
        p, y = infer(model, clean, head, gating)
        clean_f1 = float(f1_score(y, p.argmax(1), average='macro'))
        rec = {'clean_macro_f1': clean_f1, 'corruptions': {}}
        for c in corruptions:
            per_sev = []
            for s in severities:
                ld = DataLoader(CorruptedTestSet(base, c, s), batch_size=args.batch,
                                num_workers=args.workers)
                pc, yc = infer(model, ld, head, gating)
                per_sev.append(float(f1_score(yc, pc.argmax(1), average='macro')))
            rec['corruptions'][c] = {'macro_f1_by_severity': per_sev,
                                     'mean_macro_f1': float(np.mean(per_sev)),
                                     'degradation': float(clean_f1 - np.mean(per_sev))}
            print(f'  {tag:40} {c:14} mean mF1={np.mean(per_sev):.4f}')
        allm = [v['mean_macro_f1'] for v in rec['corruptions'].values()]
        rec['mean_corruption_macro_f1'] = float(np.mean(allm))
        rec['mean_degradation'] = float(clean_f1 - np.mean(allm))
        out[tag] = rec
        free(model)
    write('corruptions.json', out)


def task_complexity(args):
    models = load_checkpoint_models(args.stage)
    out = {}
    for tag, (model, head) in models.items():
        rec = {'params_m': sum(p.numel() for p in model.parameters()) / 1e6}
        try:
            from fvcore.nn import FlopCountAnalysis
            rec['gflops'] = FlopCountAnalysis(
                model, torch.randn(1, 3, 224, 224).to(DEVICE)).total() / 1e9
        except Exception as e:
            # Reported as null with a note rather than estimated. An analytic FLOP count
            # presented as a measurement is worse than an absent column.
            rec['gflops'] = None
            rec['gflops_note'] = f'fvcore unavailable ({type(e).__name__})'
        devices = ('cuda', 'cpu') if torch.cuda.is_available() else ('cpu',)
        for dev in devices:
            m = model.to(dev).eval()
            x = torch.randn(1, 3, 224, 224, device=dev)
            with torch.no_grad():
                for _ in range(10):
                    m(x)
                if dev == 'cuda':
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                for _ in range(50):
                    m(x)
                if dev == 'cuda':
                    torch.cuda.synchronize()
                rec[f'latency_ms_{dev}'] = (time.perf_counter() - t0) * 1000 / 50
            if dev == 'cuda':
                rec['peak_mem_mib'] = torch.cuda.max_memory_allocated() / 2 ** 20
        out[tag] = rec
        print(f"  {tag:50} {rec['params_m']:.2f}M")
        free(model)
    write('complexity.json', out)


def bootstrap_ci(y, p, fn, n=5000):
    idx = RNG.integers(0, len(y), size=(n, len(y)))
    vals = np.array([fn(y[i], p[i]) for i in idx])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def scored(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    per = {}
    for i, c in enumerate(CLASSES):
        m = y == i
        per[c] = {'n': int(m.sum()),
                  'recall': float((pred[m] == i).mean()) if m.any() else None}
    return {'accuracy': float(accuracy_score(y, pred)),
            'accuracy_ci95': bootstrap_ci(y, pred, accuracy_score),
            'macro_f1': float(f1_score(y, pred, average='macro')),
            'macro_f1_ci95': bootstrap_ci(
                y, pred, lambda a, b: f1_score(a, b, average='macro')),
            'per_class': per,
            'binary_false_clean_rate':
                float(((pred == 0) & (y > 0)).sum() / max(1, (y > 0).sum()))}


def task_zeroshot(args):
    models = load_checkpoint_models(args.stage)
    loader = DataLoader(WaterQualityDataset(D3, 'test', get_transforms(224, False)),
                        batch_size=args.batch, num_workers=args.workers)
    gating = SoftProbabilisticGating().to(DEVICE)
    out = {}
    for tag, (model, head) in models.items():
        p, y = infer(model, loader, head, gating)
        out[tag] = scored(y.numpy(), p.argmax(1).numpy())
        print(f"  {tag:50} D3 macro-F1={out[tag]['macro_f1']:.4f}")
        free(model)
    out['_note'] = ('D3 holds 146 images, 14-26 per class. Report as a generalisation '
                    'indication with confidence intervals, never as a benchmark.')
    write('zeroshot.json', out)


def pick_best_run(stage=None):
    """The candidate selected on VALIDATION macro-F1. Test is never consulted."""
    best, best_v = None, -1.0
    for res in sorted(RUNS.glob('*.json')):
        try:
            r = json.loads(res.read_text())
        except json.JSONDecodeError:
            continue
        if 'best_val_macro_f1' not in r:
            continue
        if stage and r.get('stage') != stage:
            continue
        if r['best_val_macro_f1'] > best_v:
            best_v, best = r['best_val_macro_f1'], r
    return best


def task_adapt(args):
    run = pick_best_run(args.stage)
    if run is None:
        print('  [!] no runs available to adapt from')
        return
    outfile = RESULTS / f'adapt_{args.fraction}pct_seed{args.seed}.json'
    if outfile.exists() and not args.force:
        print(f'  [skip] {outfile.name}')
        return

    set_seed(args.seed)
    model, head = build_from_config(run['config'])
    model.load_state_dict(torch.load(CKPT / f"{run['tag']}.pth", map_location='cpu'))
    model = model.to(DEVICE)
    gating = SoftProbabilisticGating().to(DEVICE)

    d2 = WaterQualityDataset(D2, 'train', get_transforms(224, True))
    n = int(len(d2) * args.fraction / 100)
    sub = Subset(d2, RNG.permutation(len(d2))[:n].tolist())
    tr = DataLoader(sub, batch_size=min(args.batch, max(2, n)), shuffle=True,
                    num_workers=args.workers)
    d3 = DataLoader(WaterQualityDataset(D3, 'test', get_transforms(224, False)),
                    batch_size=args.eval_batch, num_workers=args.workers)

    p0, y0 = infer(model, d3, head, gating)
    before = scored(y0.numpy(), p0.argmax(1).numpy())

    # Low learning rate, few epochs: D2 holds 213 images. This is adaptation, not retraining.
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.1,
                            weight_decay=args.weight_decay)
    for _ in range(args.adapt_epochs):
        model.train()
        for batch in tr:
            x, y = batch[0].to(DEVICE), batch[1].to(DEVICE)
            out = model(x)
            logits = out['flat_logits'] if isinstance(out, dict) else out
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    p1, y1 = infer(model, d3, head, gating)
    after = scored(y1.numpy(), p1.argmax(1).numpy())
    print(f"  D3 macro-F1 {before['macro_f1']:.4f} -> {after['macro_f1']:.4f} (n={n})")
    outfile.write_text(json.dumps({
        'tag': f'adapt_{args.fraction}pct_seed{args.seed}', 'source_run': run['tag'],
        'fraction_pct': args.fraction, 'n_adaptation_images': n, 'seed': args.seed,
        'adapt_epochs': args.adapt_epochs, 'before': before, 'after': after}, indent=2))
    print(f'  written: results/{outfile.name}')


def task_gradcam(args):
    models = load_checkpoint_models(args.stage)
    loader = DataLoader(WaterQualityDataset(DATA, 'test', get_transforms(224, False)),
                        batch_size=16, shuffle=False, num_workers=args.workers)
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        can_plot = True
    except ImportError:
        can_plot = False
        print('  matplotlib unavailable; writing summary only')
    FIGS.mkdir(parents=True, exist_ok=True)
    out = {}
    for tag, (model, head) in models.items():
        cam = CAM(model, target_layer(model))
        batch = next(iter(loader))
        x, y = batch[0].to(DEVICE), batch[1]
        h1, h2 = cam(x, plusplus=False).cpu(), cam(x, plusplus=True).cpu()
        out[tag] = {'method': 'Grad-CAM and Grad-CAM++ (true gradients w.r.t. the target '
                              'logit, not averaged activations)',
                    'layer': type(target_layer(model)).__name__,
                    'n_examples': int(len(x)),
                    'mean_activation_area': float((h1 > 0.5).float().mean())}
        if can_plot:
            img = (x.cpu() * std + mean).clamp(0, 1)
            fig, ax = plt.subplots(3, 8, figsize=(20, 8))
            for i in range(min(8, len(x))):
                for row, overlay in ((0, None), (1, h1), (2, h2)):
                    ax[row, i].imshow(img[i].permute(1, 2, 0))
                    if overlay is not None:
                        ax[row, i].imshow(overlay[i], cmap='jet', alpha=0.5)
                ax[0, i].set_title(CLASSES[y[i]], fontsize=8)
            for a_ in ax.ravel():
                a_.axis('off')
            fig.suptitle(tag)
            fig.tight_layout()
            fig.savefig(FIGS / f'{tag}_gradcam.png', dpi=130)
            plt.close(fig)
        print(f'  {tag:50} heatmaps written')
        free(model)
    write('gradcam.json', out)


def task_deletion(args):
    """Lower deletion AUC and higher insertion AUC mean the saliency map tracks evidence."""
    models = load_checkpoint_models(args.stage)
    loader = DataLoader(WaterQualityDataset(DATA, 'test', get_transforms(224, False)),
                        batch_size=args.batch, shuffle=False, num_workers=args.workers)
    steps = args.steps
    trapz = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
    out = {}
    for tag, (model, head) in models.items():
        cam = CAM(model, target_layer(model))
        del_curve, ins_curve, n_batches = np.zeros(steps + 1), np.zeros(steps + 1), 0
        for bi, (x, y, *_) in enumerate(loader):
            if bi >= args.max_batches:
                break
            x, y = x.to(DEVICE), y.to(DEVICE)
            h = cam(x)
            order = h.flatten(1).argsort(dim=1, descending=True)
            npix = order.shape[1]
            blur = F.avg_pool2d(x, 15, stride=1, padding=7)
            for s in range(steps + 1):
                k = int(npix * s / steps)
                mask = torch.ones_like(h).flatten(1)
                if k:
                    mask.scatter_(1, order[:, :k], 0.0)
                mask = mask.view_as(h).unsqueeze(1)
                with torch.no_grad():
                    for o, curve in ((model(x * mask + blur * (1 - mask)), del_curve),
                                     (model(x * (1 - mask) + blur * mask), ins_curve)):
                        lg = o['flat_logits'] if isinstance(o, dict) else o
                        curve[s] += float(lg.argmax(1).eq(y).float().mean())
            n_batches += 1
        del_curve /= max(1, n_batches)
        ins_curve /= max(1, n_batches)
        out[tag] = {'deletion_curve': del_curve.tolist(),
                    'insertion_curve': ins_curve.tolist(),
                    'deletion_auc': float(trapz(del_curve, dx=1 / steps)),
                    'insertion_auc': float(trapz(ins_curve, dx=1 / steps)),
                    'n_images': n_batches * args.batch,
                    'interpretation': 'lower deletion AUC and higher insertion AUC indicate '
                                      'the saliency map localises evidence the model uses'}
        print(f"  {tag:50} del={out[tag]['deletion_auc']:.4f} "
              f"ins={out[tag]['insertion_auc']:.4f}")
        free(model)
    write('deletion.json', out)


TASKS = {'calibration': task_calibration, 'abstention': task_abstention,
         'binary': task_binary, 'corruptions': task_corruptions,
         'complexity': task_complexity, 'zeroshot': task_zeroshot, 'adapt': task_adapt,
         'gradcam': task_gradcam, 'deletion': task_deletion}


def main():
    ap = argparse.ArgumentParser(
        description='Post-training evaluation tasks.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--task', required=True, choices=sorted(TASKS))
    ap.add_argument('--stage', default='P',
                    help='restrict to one training stage; pass "" for all')
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--eval-batch', type=int, default=128)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--corruptions', default=' '.join(CORRUPTION_FNS))
    ap.add_argument('--severities', default='1 2 3 4 5')
    ap.add_argument('--steps', type=int, default=20, help='deletion/insertion steps')
    ap.add_argument('--max-batches', type=int, default=8, help='deletion/insertion batches')
    ap.add_argument('--fraction', type=int, default=100, help='adapt: %% of D2 to use')
    ap.add_argument('--seed', type=int, default=42, help='adapt only')
    ap.add_argument('--adapt-epochs', type=int, default=10)
    ap.add_argument('--lr', type=float, default=3e-4, help='adapt only; scaled by 0.1')
    ap.add_argument('--weight-decay', type=float, default=0.05)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    a.stage = a.stage or None
    print(f'[evaluate] task={a.task} stage={a.stage} device={DEVICE}')
    TASKS[a.task](a)
    print(f'[evaluate] {a.task} done')


if __name__ == '__main__':
    main()
