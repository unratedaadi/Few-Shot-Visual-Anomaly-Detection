# Reproduction record

The official KolektorSDD image and split archives were used. Review the
[dataset terms](https://www.vicos.si/resources/kolektorsdd/) before reuse.
The preparation script keeps physical item IDs disjoint between support and test.
Normal support images are sampled from training items. Defective training images
are excluded. Test masks are used only for evaluation.

## Commands

From the code directory, install the package with its development dependencies.
Download the official archives from
[KSDD images](https://data.vicos.si/datasets/KSDD/KolektorSDD.zip) and
[splits](https://data.vicos.si/datasets/KSDD/KolektorSDD-training-splits.zip).

```bash
python scripts/prepare_kolektor.py IMAGES.zip SPLITS.zip /tmp/ksdd
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/benchmark_statistics.py /tmp/ksdd ksdd_fold0 OUTPUT
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/benchmark_statistics.py /tmp/ksdd ksdd_fold0 DINO_OUTPUT --extractor dino --weights DINO_WEIGHTS --size 112 --rank 16
```

Repeat for folds 1 and 2. The official DINOv2 ViT-B/14 weights were used for
the DINO experiment. The handcrafted experiment used rank 3 and size 112.
Both experiments use seeds 17, 29 and 43. Results are stored under
`research/results/`, with DINOv2 results in `dinov2/`.

## Limitations

The benchmark covers one product type. Cross-product transfer and WinCLIP
remain outstanding. The nearest-patch baseline uses the same features and
support images as PCA. Small resized images may erase fine cracks. PCA rank
was fixed for each feature type. The two feature experiments also use different
ranks, so their difference cannot be attributed solely to feature extraction.

The AUPRO calculation weights each connected defect region equally and
integrates up to false-positive rate 0.3. Results are averaged across folds
and support seeds. These repeated measurements are correlated.

## Reference

[Tabernik et al., Segmentation-Based Deep-Learning Approach for Surface-Defect Detection](https://doi.org/10.1007/s10845-019-01476-x)
