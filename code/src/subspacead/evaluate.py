import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from .pca import Subspace
from .nearest import NearestPatch
from .metrics import safe_auc, aupro


def images(directory):
    return sorted(p for p in directory.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, help="MVTec AD directory")
    p.add_argument("category")
    p.add_argument("--shots", type=int, choices=[1, 2, 4, 8], default=1)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--method", choices=["pca", "nearest"], default="pca")
    p.add_argument("--extractor", choices=["dino", "statistics"], default="dino")
    p.add_argument("--size", type=int, default=448)
    p.add_argument("--device", default="cpu")
    p.add_argument("--no-maps", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    from .features import DinoFeatures, PatchStatistics
    category = args.root / args.category
    normal = images(category / "train/good")
    if len(normal) < args.shots:
        raise ValueError("insufficient normal support images")
    chosen = np.random.default_rng(args.seed).choice(len(normal), args.shots, replace=False)
    support = [normal[i] for i in chosen]
    extractor = (DinoFeatures if args.extractor == "dino" else PatchStatistics)(args.device, args.size)

    def features(path):
        with Image.open(path) as im:
            return extractor(im)

    model = Subspace(args.rank) if args.method == "pca" else NearestPatch()
    model.fit(np.concatenate([features(path) for path in support]))
    scores, labels, masks = [], [], []
    args.output.mkdir(parents=True, exist_ok=True)
    test_paths = sorted(p for directory in (category / "test").glob("*")
                        if directory.is_dir() for p in images(directory))
    for path in test_paths:
        tokens = features(path)
        side = args.size // 14
        grid = model.score(tokens).reshape(side, side).astype(np.float32)
        heat = np.asarray(Image.fromarray(grid).resize((args.size, args.size), Image.Resampling.BILINEAR))
        heat = gaussian_filter(heat, sigma=4)
        if path.parent.name == "good":
            mask = np.zeros(heat.shape, dtype=bool)
        else:
            mask_dir = category / "ground_truth" / path.parent.name
            candidates = [mask_dir / (path.stem + "_mask.png"), mask_dir / (path.stem + ".png")]
            mask_path = next((p for p in candidates if p.exists()), candidates[0])
            with Image.open(mask_path) as im:
                mask = np.asarray(im.convert("L").resize((args.size, args.size), Image.Resampling.NEAREST)) > 0
        labels.append(int(mask.any()))
        masks.append(mask)
        scores.append(heat)
        if not args.no_maps:
            dest = args.output / "maps" / path.parent.name
            dest.mkdir(parents=True, exist_ok=True)
            np.save(dest / (path.stem + ".npy"), heat)
    if not scores:
        raise ValueError("empty test set")
    maps = np.stack(scores)
    truth = np.stack(masks)
    result = {
        "method": args.method,
        "extractor": args.extractor,
        "category": args.category, "shots": args.shots, "seed": args.seed,
        "rank": len(model.components) if args.method == "pca" else None,
        "size": args.size, "device": args.device,
        "support": [str(path.relative_to(args.root)) for path in support],
        "image_auroc": safe_auc(labels, maps.reshape(len(maps), -1).max(axis=1)),
        "pixel_auroc": safe_auc(truth, maps),
        "aupro_0_3": aupro(truth, maps),
        "test_images": len(maps),
    }
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
