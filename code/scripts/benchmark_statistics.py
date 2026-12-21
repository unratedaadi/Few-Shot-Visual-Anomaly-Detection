"""Run matched PCA and nearest-patch experiments with cached image features."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from subspacead.evaluate import images
from subspacead.features import PatchStatistics, DinoFeatures
from subspacead.metrics import safe_auc, aupro
from subspacead.nearest import NearestPatch
from subspacead.pca import Subspace

p = argparse.ArgumentParser()
p.add_argument("root", type=Path)
p.add_argument("category")
p.add_argument("output", type=Path)
p.add_argument("--size", type=int, default=112)
p.add_argument("--rank", type=int, default=3)
p.add_argument("--extractor", choices=["statistics", "dino"], default="statistics")
p.add_argument("--weights", type=Path)
p.add_argument("--device", default="cpu")
args = p.parse_args()
base = args.root / args.category
extract = (DinoFeatures(args.device, args.size, args.weights) if args.extractor == "dino"
           else PatchStatistics(size=args.size))


def features(path):
    with Image.open(path) as image:
        return extract(image)


normal = images(base / "train/good")
indices = sorted({int(i) for seed in (17, 29, 43)
                  for i in np.random.default_rng(seed).choice(len(normal), 8, replace=False)})
selected = {i for seed in (17, 29, 43) for shots in (1, 2, 4, 8)
            for i in np.random.default_rng(seed).choice(len(normal), shots, replace=False)}
paths = sorted(p for d in (base / "test").glob("*") if d.is_dir() for p in images(d))
with ThreadPoolExecutor(max_workers=1 if args.extractor == "dino" else 16) as pool:
    support_features = dict(zip(selected, pool.map(features, [normal[i] for i in selected])))
    test_features = list(pool.map(features, paths))


def read_mask(path):
    if path.parent.name == "good":
        return np.zeros((args.size, args.size), dtype=bool)
    else:
        folder = base / "ground_truth" / path.parent.name
        candidates = [folder / (path.stem + "_mask.png"), folder / (path.stem + ".png")]
        mask_path = next((p for p in candidates if p.exists()), candidates[0])
        with Image.open(mask_path) as image:
            return np.asarray(image.convert("L").resize(
                (args.size, args.size), Image.Resampling.NEAREST)) > 0


with ThreadPoolExecutor(max_workers=16) as pool:
    masks = list(pool.map(read_mask, paths))
truth = np.stack(masks)
labels = truth.reshape(len(truth), -1).any(axis=1)
side = args.size // 14
for shots in (1, 2, 4, 8):
    for seed in (17, 29, 43):
        chosen = np.random.default_rng(seed).choice(len(normal), shots, replace=False)
        support = np.concatenate([support_features[i] for i in chosen])
        for method in ("pca", "nearest"):
            model = Subspace(args.rank) if method == "pca" else NearestPatch()
            model.fit(support)
            maps = []
            for tokens in test_features:
                grid = model.score(tokens).reshape(side, side).astype(np.float32)
                resized = Image.fromarray(grid).resize((args.size, args.size), Image.Resampling.BILINEAR)
                maps.append(gaussian_filter(np.asarray(resized), sigma=4))
            maps = np.stack(maps)
            row = {
                "category": args.category, "method": method, "extractor": args.extractor,
                "shots": shots, "seed": seed, "size": args.size, "rank": args.rank if method == "pca" else None,
                "support": [str(normal[i].relative_to(args.root)) for i in chosen],
                "test_images": len(paths),
                "image_auroc": safe_auc(labels, maps.reshape(len(maps), -1).max(axis=1)),
                "pixel_auroc": safe_auc(truth, maps), "aupro_0_3": aupro(truth, maps),
            }
            out = args.output / args.category / method / f"shot{shots}_seed{seed}"
            out.mkdir(parents=True, exist_ok=True)
            (out / "metrics.json").write_text(json.dumps(row, indent=2) + "\n")
            print(method, shots, seed, flush=True)
