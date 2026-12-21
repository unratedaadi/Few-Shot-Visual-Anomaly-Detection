"""Prepare KSDD using the official archive and group-level split archive."""
import argparse
import io
import pickle
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image


class ListOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError("unexpected class in split file")


p = argparse.ArgumentParser()
p.add_argument("images", type=Path)
p.add_argument("splits", type=Path)
p.add_argument("output", type=Path)
args = p.parse_args()
with zipfile.ZipFile(args.splits) as splits:
    train, test, _ = ListOnlyUnpickler(io.BytesIO(splits.read("split.pyb")), encoding="latin1").load()
with zipfile.ZipFile(args.images) as archive:
    for fold in range(len(test)):
        train_ids, test_ids = set(train[fold]), set(test[fold])
        assert train_ids.isdisjoint(test_ids)
        root = args.output / f"ksdd_fold{fold}"
        for entry in archive.namelist():
            if not entry.endswith(".jpg"):
                continue
            item, filename = entry.split("/")
            if item not in train_ids and item not in test_ids:
                continue
            mask_name = f"{item}/{Path(filename).stem}_label.bmp"
            with Image.open(io.BytesIO(archive.read(mask_name))) as image:
                mask = image.convert("L")
                defect = np.asarray(mask).max() > 0
                if item in train_ids and defect:
                    continue
                kind = ("defect" if defect else "good")
                split = "train" if item in train_ids else "test"
                dest = root / split / kind
                dest.mkdir(parents=True, exist_ok=True)
                stem = f"{item}_{Path(filename).stem}"
                (dest / (stem + ".jpg")).write_bytes(archive.read(entry))
                if split == "test" and defect:
                    target = root / "ground_truth" / kind
                    target.mkdir(parents=True, exist_ok=True)
                    mask.save(target / (stem + ".png"))
