import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

p = argparse.ArgumentParser()
p.add_argument("root", type=Path)
args = p.parse_args()
groups = defaultdict(list)
for path in args.root.rglob("metrics.json"):
    row = json.loads(path.read_text())
    groups[(row["category"], row["method"], row["shots"])].append(row)
for key, rows in sorted(groups.items()):
    summary = {}
    for metric in ("image_auroc", "pixel_auroc", "aupro_0_3"):
        values = [r[metric] for r in rows if r[metric] is not None]
        summary[metric] = {"mean": mean(values) if values else None,
                           "sd": stdev(values) if len(values) > 1 else None}
    print(json.dumps({"category": key[0], "method": key[1], "shots": key[2], "runs": len(rows), **summary}))
