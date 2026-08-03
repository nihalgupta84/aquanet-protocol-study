"""Classical (non-deep) baselines: hand-crafted colour and texture features.

Their purpose in the study is not to compete with the CNNs. It is to establish how much of
the task is solvable from generic image statistics, which bounds how much credit any
architecture can claim. Read alongside the shortcut probe in scripts/shortcut_probe.py.

Features: RGB and HSV histograms, channel moments, LBP at two scales, GLCM Haralick
descriptors and a coarse HOG.
"""
from pathlib import Path

import numpy as np
import cv2
from joblib import Parallel, delayed
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops, hog
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, classification_report
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data' / 'cleaned_water_dataset'
CLASSES = ['clean', 'algae', 'debris', 'foam', 'oil', 'turbid', 'uncertain']
SEEDS = [7, 21, 42, 1337, 2024]
GLCM_PROPS = ('contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM')
XGB_THREADS = 16


# ------------------------------------------------------------------ data

def split_index(split):
    """(paths, labels) for one split, in the directory layout the deep loader uses."""
    root = DATA / split
    items = []
    for ci, c in enumerate(CLASSES):
        d = root / 'clean' if c == 'clean' else root / 'contaminated' / c
        for p in sorted(d.rglob('*')):
            if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}:
                items.append((str(p), ci))
    paths = [i[0] for i in items]
    y = np.array([i[1] for i in items], dtype=np.int64)
    return paths, y


# ------------------------------------------------------------------ features

def features_one(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return np.zeros(FEATURE_DIM, dtype=np.float32)
    # Same resize as transforms.py: aspect ratio is NOT preserved. Deliberate -- see docstring.
    img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_LINEAR)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    f = []
    # Colour histograms, L1-normalised so image size cannot leak in.
    for src, chans, rngs in ((img, (0, 1, 2), ((0, 256),) * 3),
                             (hsv, (0, 1, 2), ((0, 180), (0, 256), (0, 256)))):
        for ch, rng in zip(chans, rngs):
            h = cv2.calcHist([src], [ch], None, [32], list(rng)).flatten()
            f.append(h / (h.sum() + 1e-8))
    # Channel moments.
    f.append(np.concatenate([img.mean((0, 1)), img.std((0, 1)), hsv.mean((0, 1)), hsv.std((0, 1))]))

    # LBP at two scales, uniform patterns.
    for P, R in ((8, 1), (16, 2)):
        lbp = local_binary_pattern(gray, P, R, method='uniform')
        h, _ = np.histogram(lbp, bins=P + 2, range=(0, P + 2))
        f.append(h / (h.sum() + 1e-8))

    # GLCM Haralick descriptors, 32 grey levels, 2 distances x 4 angles.
    q = (gray // 8).astype(np.uint8)
    glcm = graycomatrix(q, distances=[1, 2], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=32, symmetric=True, normed=True)
    f.append(np.concatenate([graycoprops(glcm, p).flatten() for p in GLCM_PROPS]))

    # HOG on a downscaled grey image; coarse cells keep the dimension comparable to the rest.
    small = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
    f.append(hog(small, orientations=9, pixels_per_cell=(32, 32), cells_per_block=(2, 2),
                 block_norm='L2-Hys', feature_vector=True))

    return np.concatenate(f).astype(np.float32)


FEATURE_DIM = 6 * 32 + 12 + 10 + 18 + len(GLCM_PROPS) * 8 + 3 * 3 * 4 * 9


def extract(paths, jobs):
    t0 = time.time()
    X = np.vstack(Parallel(n_jobs=jobs, batch_size=32)(delayed(features_one)(p) for p in paths))
    print(f'  {len(paths)} images -> {X.shape} in {time.time() - t0:.1f}s', flush=True)
    return X


# ------------------------------------------------------------------ models

def class_weights(y):
    """Balanced weights normalised to mean 1, matching the deep pipeline's loss weighting."""
    counts = np.bincount(y, minlength=len(CLASSES)).astype(float)
    w = len(y) / (len(CLASSES) * np.maximum(counts, 1))
    return w / w.mean()


def grids():
    """Six trials per model -- the same tuning budget every deep model got in Stage T."""
    return {
        'logreg': [{'C': c} for c in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)],
        'random_forest': [{'n_estimators': n, 'max_features': m}
                          for n in (300, 600) for m in ('sqrt', 'log2', 0.2)],
        'svm_rbf': [{'C': c, 'gamma': g} for c in (1.0, 10.0, 100.0) for g in ('scale', 'auto')],
        'xgboost': [{'max_depth': d, 'learning_rate': lr}
                    for d in (4, 6, 8) for lr in (0.05, 0.1)],
    }


def build(name, hp, y_train, seed):
    w = class_weights(y_train)
    cw = {i: float(v) for i, v in enumerate(w)}
    if name == 'logreg':
        return make_pipeline(StandardScaler(),
                             LogisticRegression(C=hp['C'], max_iter=3000, class_weight=cw,
                                                random_state=seed, n_jobs=-1))
    if name == 'random_forest':
        return RandomForestClassifier(n_estimators=hp['n_estimators'],
                                      max_features=hp['max_features'], class_weight=cw,
                                      random_state=seed, n_jobs=-1)
    if name == 'svm_rbf':
        return make_pipeline(StandardScaler(),
                             SVC(C=hp['C'], gamma=hp['gamma'], kernel='rbf', class_weight=cw,
                                 probability=False, random_state=seed))
    if name == 'xgboost':
        # n_jobs is capped deliberately. On a 256-core host `n_jobs=-1` spawns hundreds of
        # threads over a 1956-row problem and spends all of its time in synchronisation:
        # measured 1053 s per trial unbounded against ~20 s at 16 threads, same result.
        return XGBClassifier(max_depth=hp['max_depth'], learning_rate=hp['learning_rate'],
                             n_estimators=400, subsample=0.8, colsample_bytree=0.8,
                             tree_method='hist', num_class=len(CLASSES),
                             objective='multi:softprob', random_state=seed,
                             n_jobs=XGB_THREADS, eval_metric='mlogloss')
    raise ValueError(name)


def fit_predict(name, hp, Xtr, ytr, Xev, seed):
    m = build(name, hp, ytr, seed)
    if name == 'xgboost':
        w = class_weights(ytr)
        m.fit(Xtr, ytr, sample_weight=w[ytr])
    else:
        m.fit(Xtr, ytr)
    return m.predict(Xev)


