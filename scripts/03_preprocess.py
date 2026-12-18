# scripts/03_preprocess.py
"""Preprocess ISIC 2018 -> resized (+CLAHE) images with stratified splits.

Outputs under data/processed:
    images/{train,val,test}/*.jpg
    labels_{train,val,test}.csv   (columns: image,label)
    class_distribution.json
Writes logs/preprocess_report.json.

Modes:
    --source isic2018   raw zips extracted in data/raw (from 02_download_isic.py)
    --source ham10000   HAM10000 metadata CSV (image_id,dx) + images in data/raw/ham10000
    --source synthetic  deterministic synthetic dataset (no download needed)
    --source auto       use processed data if present, else isic2018 if raw exists,
                        otherwise stop
    --limit N           process only first N images (quick pipeline test)
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.data import (ISIC2018_CLASSES, SyntheticSkinDataset,
                        labels_from_ham10000, labels_from_isic_gt,
                        load_lesion_map, stratified_split,
                        stratified_split_by_lesion)

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
LOG_PATH = ROOT / "logs" / "preprocess_report.json"


def find_isic_gt_csv():
    for p in RAW_DIR.rglob("*.csv"):
        name = p.name.lower()
        if "groundtruth" in name or "gt" in name:
            return p
    return None


def find_isic_images_dir():
    candidates = [
        RAW_DIR / "ISIC2018_Task3_Training_Input",
        RAW_DIR / "images",
    ]
    for c in candidates:
        if c.is_dir() and any(c.glob('*.jpg')):
            return c
    for sub in RAW_DIR.rglob("*"):
        if sub.is_dir() and sub.name == "ISIC2018_Task3_Training_Input":
            return sub
    return None


def apply_clahe(img_bgr, clip_limit=2.0):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def process_isic(source, out_dir, img_size, use_clahe, limit):
    gt_csv = find_isic_gt_csv()
    images_dir = find_isic_images_dir()
    if gt_csv is None:
        raise FileNotFoundError(f"ISIC ground-truth CSV not found under {RAW_DIR}; run 02_download_isic.py")
    if images_dir is None:
        raise FileNotFoundError(f"ISIC images dir not found under {RAW_DIR}; run 02_download_isic.py")

    unified_csv = RAW_DIR / "labels_unified.csv"
    df = labels_from_isic_gt(gt_csv, unified_csv)
    print(f"[labels] {len(df)} rows from {gt_csv.name}")

    if limit:
        df = df.head(limit)
        print(f"[labels] limited to {len(df)} rows")

    meta = {'images_dir': str(images_dir)}

    # leakage-free split by lesion_id (HAM10000 = ISIC2018 Task 3 train set;
    # 7,470 unique lesions among 10k images -> random split leaks duplicates)
    meta_lesion = RAW_DIR / "HAM10000_metadata.csv"
    lesion_map = load_lesion_map(meta_lesion) if meta_lesion.exists() else {}
    stem = df['image'].str.replace(r'\.(jpg|jpeg|png)$', '', regex=True)
    hits = stem.isin(lesion_map)
    coverage = float(hits.mean()) if len(hits) else 0.0
    if not lesion_map or coverage != 1.0:
        raise ValueError(f"Complete data/raw/HAM10000_metadata.csv required (coverage {coverage:.1%})")
    df = df.copy()
    df['lesion_id'] = stem.map(lesion_map)
    splits = stratified_split_by_lesion(
        df, lesion_col='lesion_id', label_col='label',
        train=source['train_split'], val=source['val_split'],
        test=source['test_split'], seed=42)
    meta['split_mode'] = 'lesion_id'
    n_lesions = df['lesion_id'].nunique()
    print(f"[split] by lesion_id ({n_lesions} lesions, coverage {coverage:.1%})")
    return splits, meta


def process_ham10000(source, out_dir, img_size, use_clahe, limit):
    meta_csv = next(RAW_DIR.rglob("HAM10000_metadata.csv"), None)
    if meta_csv is None:
        raise FileNotFoundError("HAM10000_metadata.csv not found under data/raw")
    unified_csv = RAW_DIR / "labels_unified.csv"
    df = labels_from_ham10000(meta_csv, unified_csv)
    if limit:
        df = df.head(limit)
    splits = stratified_split(df, 'label', train=source['train_split'],
                              val=source['val_split'], test=source['test_split'], seed=42)
    images_dir = RAW_DIR / "ham10000"
    return splits, {'images_dir': str(images_dir)}


def process_synthetic(source, out_dir, img_size, use_clahe, limit):
    n_per_class = 64
    tmp = SyntheticSkinDataset(n_per_class=n_per_class, img_size=img_size,
                               n_classes=source['num_classes'], seed=42,
                               transform=None)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ('train', 'val', 'test'):
        (out_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
    rows = []
    for idx in range(len(tmp)):
        label = idx % source['num_classes']
        r = idx % 10
        split = 'train' if r < 8 else ('val' if r < 9 else 'test')
        rng = np.random.RandomState(42 + idx)
        img = tmp._generate(rng, label)  # uint8 HWC RGB (raw, no transform)
        fname = f"synth_{idx:05d}.jpg"
        cv2.imwrite(str(out_dir / 'images' / split / fname),
                    cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        rows.append({'image': fname, 'label': ISIC2018_CLASSES[label],
                     'split': split})
    df = pd.DataFrame(rows)
    splits = [df[df['split'] == s][['image', 'label']].reset_index(drop=True)
              for s in ('train', 'val', 'test')]
    return splits, {'images_dir': 'synthetic'}


def main():
    import yaml
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=str(ROOT / 'configs' / 'config.yaml'))
    ap.add_argument('--source', default='isic2018',
                    choices=['auto', 'isic2018', 'ham10000', 'synthetic'])
    ap.add_argument('--limit', type=int, default=0, help='process only first N images')
    ap.add_argument('--force', action='store_true', help='reprocess even if outputs exist')
    args = ap.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    ds_cfg = config['dataset']

    out_dir = Path(ds_cfg.get('processed_dir', './data/processed'))
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    report = {'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
              'img_size': ds_cfg['img_size'],
              'use_clahe': bool(ds_cfg.get('use_clahe', True)),
              'limit': args.limit}

    done_marker = out_dir / 'labels_train.csv'
    if done_marker.exists() and not args.force and args.source == 'auto':
        print(f"[skip] processed data already exists: {done_marker}")
        report['action'] = 'skipped (already processed)'
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_PATH, 'w') as f:
            json.dump(report, f, indent=2)
        return

    source = args.source
    if source == 'auto':
        if done_marker.exists() and not args.force:
            source = 'processed'
        elif find_isic_gt_csv() and find_isic_images_dir():
            source = 'isic2018'
        else:
            raise FileNotFoundError('Download ISIC 2018 Task 3 before preprocessing.')
    report['source'] = source
    print(f"[preprocess] source={source}")

    if source == 'isic2018':
        splits, meta = process_isic(ds_cfg, out_dir, ds_cfg['img_size'],
                                    report['use_clahe'], args.limit)
        write_real = True
    elif source == 'ham10000':
        splits, meta = process_ham10000(ds_cfg, out_dir, ds_cfg['img_size'],
                                        report['use_clahe'], args.limit)
        write_real = True
    elif source == 'synthetic':
        splits, meta = process_synthetic(ds_cfg, out_dir, ds_cfg['img_size'],
                                         report['use_clahe'], args.limit)
        write_real = False
    else:
        print("[skip] nothing to do")
        return

    # save split CSVs
    for split, df in zip(('train', 'val', 'test'), splits):
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / f"labels_{split}.csv", index=False)
        print(f"[split] {split}: {len(df)} images")

    # process real images (resize + CLAHE); reuse previously processed files
    # by moving them to their new split dir (instant, same volume)
    if write_real:
        images_dir = Path(meta['images_dir'])
        existing = {}
        for s in ('train', 'val', 'test'):
            d = out_dir / 'images' / s
            if d.is_dir():
                for p in d.glob('*.jpg'):
                    existing[p.name] = p
        t0 = time.time()
        for split, df in zip(('train', 'val', 'test'), splits):
            split_dir = out_dir / 'images' / split
            split_dir.mkdir(parents=True, exist_ok=True)
            for i, row in enumerate(df.itertuples(index=False)):
                dst = split_dir / row.image
                if dst.exists():
                    continue
                cached = existing.get(row.image)
                if cached is not None and cached != dst:
                    os.replace(str(cached), str(dst))
                    continue
                src = images_dir / row.image
                img = cv2.imread(str(src))
                if img is None:
                    raise OSError(f"Cannot read {src}")
                if report['use_clahe']:
                    img = apply_clahe(img)
                img = cv2.resize(img, (report['img_size'], report['img_size']))
                cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if (i + 1) % 500 == 0:
                    print(f"  [{split}] {i+1}/{len(df)}")
        # final counts AFTER all moves between split dirs are done
        for split in ('train', 'val', 'test'):
            n = len(list((out_dir / 'images' / split).glob('*.jpg')))
            print(f"[done] {split}: {n} files")
        report['processing_seconds'] = round(time.time() - t0, 1)
    report['split_mode'] = meta.get('split_mode', 'synthetic')

    # class distribution
    dist = {}
    for split, df in zip(('train', 'val', 'test'), splits):
        dist[split] = df['label'].value_counts().to_dict()
    with open(out_dir / 'class_distribution.json', 'w') as f:
        json.dump(dist, f, indent=2)
    report['class_distribution'] = dist
    report['output_dir'] = str(out_dir)

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"report: {LOG_PATH}")


if __name__ == "__main__":
    main()
