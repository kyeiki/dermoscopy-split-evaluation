# utils/data.py
"""Datasets, transforms and label handling for ISIC 2018 / HAM10000 / synthetic."""
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

ISIC2018_CLASSES = ['MEL', 'NV', 'BCC', 'AKIEC', 'BKL', 'DF', 'VASC']
CLASS_TO_IDX = {c: i for i, c in enumerate(ISIC2018_CLASSES)}


def build_transforms(img_size=224, train=True, use_clahe=False):
    """Albumentations pipeline: Resize (+CLAHE) (+augment) + Normalize + ToTensor."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    ops = [A.Resize(img_size, img_size)]
    if use_clahe:
        ops.append(A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0))
    if train:
        ops += [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1,
                               rotate_limit=15, p=0.5),
        ]
    ops += [
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ]
    return A.Compose(ops)


class ISICDataset(Dataset):
    """Image-folder dataset driven by a labels CSV (columns: image,label).

    labels_csv may be a path or a pandas DataFrame (already sampled/subset).
    """

    def __init__(self, image_dir, labels_csv, transform=None,
                 file_col='image', label_col='label'):
        self.image_dir = Path(image_dir)
        self.df = labels_csv if isinstance(labels_csv, pd.DataFrame) \
            else pd.read_csv(labels_csv)
        self.transform = transform

        labels = self.df[label_col]
        if labels.dtype == object:
            self.labels = labels.map(
                lambda x: CLASS_TO_IDX[x] if x in CLASS_TO_IDX else int(x)).tolist()
        else:
            self.labels = labels.astype(int).tolist()
        self.files = self.df[file_col].tolist()

    def __len__(self):
        return len(self.df)

    def stratified_subset(self, n, seed=42):
        """Class-balanced random subset of ~n images; returns a new dataset."""
        rng = np.random.RandomState(seed)
        labels_arr = np.array(self.labels)
        idx = []
        for c in np.unique(labels_arr):
            c_idx = np.where(labels_arr == c)[0]
            take = min(len(c_idx), max(1, int(round(n * len(c_idx) / len(labels_arr)))))
            idx.extend(rng.choice(c_idx, size=take, replace=False).tolist())
        rng.shuffle(idx)
        sub_df = self.df.iloc[idx].reset_index(drop=True)
        return ISICDataset(self.image_dir, sub_df, transform=self.transform)

    def __getitem__(self, idx):
        fname = self.files[idx]
        if not str(fname).lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            fname = f"{fname}.jpg"
        path = self.image_dir / fname
        img = cv2.imread(str(path))
        if img is None:
            img = np.zeros((224, 224, 3), dtype=np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        label = self.labels[idx]
        if self.transform is not None:
            img = self.transform(image=img)['image']
        else:
            img = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        return img, label


class SyntheticSkinDataset(Dataset):
    """Deterministic synthetic 'skin lesion' images (pipeline testing / smoke).

    Class signal: per-class lesion color palette, blob count and size.
    """

    PALETTE = [
        (45, 25, 35),    # 0 MEL  dark melanocytic
        (120, 85, 65),   # 1 NV   brown nevus
        (205, 150, 120), # 2 BCC  pearly
        (90, 60, 50),    # 3 AKIEC reddish
        (165, 125, 105), # 4 BKL  tan
        (60, 40, 65),    # 5 DF   purple-brown
        (230, 195, 175), # 6 VASC vascular
    ]

    def __init__(self, n_per_class=32, img_size=224, n_classes=7, seed=42,
                 transform=None):
        self.n_per_class = n_per_class
        self.img_size = img_size
        self.n_classes = n_classes
        self.seed = seed
        self.transform = transform

    def __len__(self):
        return self.n_per_class * self.n_classes

    def _generate(self, rng, label):
        s = self.img_size
        base = np.array([185, 165, 155], np.float32) + rng.randint(-18, 18, 3)
        img = np.ones((s, s, 3), np.float32) * base
        color = np.array(self.PALETTE[label % len(self.PALETTE)], np.float32)
        color = np.clip(color + rng.randint(-22, 22, 3), 0, 255)
        n_blob = 1 + label % 3
        for _ in range(n_blob):
            c = np.clip(color + rng.randint(-18, 18, 3), 0, 255)
            ax = s // 7 + rng.randint(0, s // 5)
            ay = s // 7 + rng.randint(0, s // 5)
            cx = rng.randint(s // 4, 3 * s // 4)
            cy = rng.randint(s // 4, 3 * s // 4)
            cv2.ellipse(img, (cx, cy), (ax, ay), rng.randint(0, 180), 0, 360,
                        (float(c[0]), float(c[1]), float(c[2])), -1)
        img = cv2.GaussianBlur(img, (7, 7), 0)
        noise = rng.randint(0, 10, img.shape).astype(np.float32)
        img = np.clip(img + noise, 0, 255).astype(np.uint8)
        return img

    def __getitem__(self, idx):
        label = idx % self.n_classes
        rng = np.random.RandomState(self.seed + idx)
        img = self._generate(rng, label)
        if self.transform is not None:
            img = self.transform(image=img)['image']
        else:
            img = torch.from_numpy(
                img.transpose(2, 0, 1).astype(np.float32)) / 255.0
        return img, label


def stratified_split(df, label_col='label', train=0.8, val=0.1, test=0.1,
                     seed=42):
    """Stratified train/val/test split; returns three DataFrames."""
    rng = np.random.RandomState(seed)
    train_parts, val_parts, test_parts = [], [], []
    for label, group in df.groupby(label_col):
        idx = rng.permutation(len(group))
        n = len(group)
        n_train = int(round(train * n))
        n_val = int(round(val * n))
        i_train = idx[:n_train]
        i_val = idx[n_train:n_train + n_val]
        i_test = idx[n_train + n_val:]
        train_parts.append(group.iloc[i_train])
        val_parts.append(group.iloc[i_val])
        if len(i_test) == 0 and n >= 3:  # guarantee at least one test sample
            i_test = [idx[0]]
        test_parts.append(group.iloc[i_test])
    out = [pd.concat(parts).reset_index(drop=True)
           for parts in (train_parts, val_parts, test_parts)]
    if sum(len(x) for x in out) == 0:
        raise ValueError("empty split")
    return out


def stratified_split_by_lesion(df, lesion_col='lesion_id', label_col='label',
                               train=0.8, val=0.1, test=0.1, seed=42):
    """Leakage-free split: all images of one lesion stay in the same split.

    Lesions are grouped by label (stratified), then unique lesions are assigned
    to train/val/test. Images follow their lesion. Prevents near-duplicate
    images of the same lesion landing in different splits (HAM10000/ISIC2018
    has ~6.7k lesions for 10k images).
    """
    rng = np.random.RandomState(seed)
    lesion_labels = df.groupby(lesion_col)[label_col].first().reset_index()
    # columns: [lesion_id, label] — one row per unique lesion
    assign = {}
    for label, group in lesion_labels.groupby(label_col):
        ids = rng.permutation(group[lesion_col].tolist())
        n = len(ids)
        n_tr = int(round(train * n))
        n_va = int(round(val * n))
        i_tr, i_va, i_te = ids[:n_tr], ids[n_tr:n_tr + n_va], ids[n_tr + n_va:]
        if len(i_te) == 0 and n >= 3:
            i_te = [i_tr[-1]]
            i_tr = i_tr[:-1]
        for lid in i_tr:
            assign[lid] = 'train'
        for lid in i_va:
            assign[lid] = 'val'
        for lid in i_te:
            assign[lid] = 'test'
    split_col = df[lesion_col].map(assign)
    out = [df[split_col == s].reset_index(drop=True)
           for s in ('train', 'val', 'test')]
    # verify no lesion leakage
    for a, b in ((0, 1), (0, 2), (1, 2)):
        overlap = set(out[a][lesion_col]) & set(out[b][lesion_col])
        assert not overlap, f"lesion leakage between splits: {len(overlap)}"
    return out


def load_lesion_map(meta_csv):
    """HAM10000 metadata -> {image_id (no ext): lesion_id}."""
    df = pd.read_csv(meta_csv)
    return dict(zip(df['image_id'].astype(str), df['lesion_id'].astype(str)))


def labels_from_isic_gt(gt_csv, out_csv):
    """ISIC2018 Task3 GroundTruth (one-hot) -> unified (image,label) CSV."""
    df = pd.read_csv(gt_csv)
    df.columns = [c.strip() for c in df.columns]
    class_cols = [c for c in ISIC2018_CLASSES if c in df.columns]
    if not class_cols:
        raise ValueError(f"no ISIC class columns found in {gt_csv}: {df.columns.tolist()}")
    df['label'] = df[class_cols].values.argmax(axis=1)
    df['label'] = df['label'].map(lambda i: ISIC2018_CLASSES[i])
    out = df[['image', 'label']].copy()
    out['image'] = out['image'].apply(
        lambda x: x if str(x).lower().endswith('.jpg') else f"{x}.jpg")
    out.to_csv(out_csv, index=False)
    return out


def labels_from_ham10000(meta_csv, out_csv):
    """HAM10000 metadata (image_id, dx) -> unified (image,label) CSV."""
    df = pd.read_csv(meta_csv)
    out = pd.DataFrame({
        'image': df['image_id'].apply(lambda x: f"{x}.jpg"),
        'label': df['dx'],
    })
    out.to_csv(out_csv, index=False)
    return out
