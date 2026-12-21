# Few-Shot Visual Anomaly Detection

## Research question

How does normal support set size affect detection and localization of industrial
anomalies across product categories?

## Literature

SubspaceAD models normal DINOv2 patch features with PCA and scores reconstruction
residuals. WinCLIP uses vision-language representations for zero- and few-shot
inspection. Both provide relevant comparisons for scarce normal examples.

## Method

For support feature matrix X, compute mean μ and principal directions V. For a
query patch x, score the Euclidean norm of (x−μ)−VVᵀ(x−μ). Reshape patch scores
to a grid, resize and smooth to obtain a pixel map. The maximum is the image score.

## Architecture

```mermaid
flowchart LR
 A[Normal support images] --> B[Frozen DINOv2]
 B --> C[PCA fit]
 D[Query image] --> B
 B --> E[Patch features]
 C --> F[Residual scoring]
 E --> F
 F --> G[Pixel map and image score]
```

## Protocol

Evaluate 1, 2, 4 and 8 normal support images with seeds 17, 29 and 43.
Use official test masks only for evaluation. Repeat across categories. Report
image AUROC, pixel AUROC and normalized AUPRO at FPR 0.3. Compare WinCLIP
under the same support selections and preprocessing when available.
The implemented nearest-patch baseline uses the same DINOv2 features and
support selections as PCA, isolating the effect of the normality model.

## Results

### Frozen DINOv2 features

The DINOv2 ViT-B/14 experiment completed 72 runs on the same three KSDD
group splits and support seeds. Images were resized to 112 × 112, PCA rank
was 16, and scores were interpolated and smoothed with sigma 4. The table
shows percentage means over nine fold/seed combinations.

| Method | Shots | Image AUROC | Pixel AUROC | AUPRO |
|---|---:|---:|---:|---:|
| PCA | 1 | 84.92 | 88.49 | 57.37 |
| PCA | 2 | 85.14 | 88.33 | 57.36 |
| PCA | 4 | 89.62 | 91.58 | 64.22 |
| PCA | 8 | 89.21 | 92.04 | 65.50 |
| Nearest patch | 1 | 84.69 | 87.95 | 56.95 |
| Nearest patch | 2 | 85.36 | 88.05 | 57.32 |
| Nearest patch | 4 | 89.29 | 89.96 | 62.19 |
| Nearest patch | 8 | 89.99 | 90.53 | 64.28 |

PCA improves localization at four and eight shots relative to nearest
patches in this benchmark. Image AUROC favors nearest patches at eight shots.
The runs are recorded under `research/results/dinov2/`. These results use a
simplified implementation and low input resolution. They do not establish
performance on other products or reproduce the original paper's protocol.

### Handcrafted feature comparison

The KSDD handcrafted-feature experiment completed 72 runs across three official
group splits, four shot counts, three support seeds and two methods. The table
shows unweighted means across the nine fold/seed combinations, as percentages.
These measurements use 112-pixel images, 14-pixel patches, RGB and gradient
statistics, PCA rank 3, bilinear interpolation and Gaussian smoothing with sigma 4.

| Method | Shots | Image AUROC | Pixel AUROC | AUPRO |
|---|---:|---:|---:|---:|
| PCA | 1 | 73.32 | 80.07 | 38.20 |
| PCA | 2 | 77.51 | 82.94 | 46.42 |
| PCA | 4 | 82.13 | 88.79 | 56.20 |
| PCA | 8 | 83.44 | 88.85 | 55.67 |
| Nearest patch | 1 | 59.41 | 66.64 | 18.00 |
| Nearest patch | 2 | 61.61 | 73.00 | 22.82 |
| Nearest patch | 4 | 61.91 | 76.22 | 25.90 |
| Nearest patch | 8 | 66.59 | 79.44 | 29.10 |

Per-run metrics and support filenames are stored in `research/results/ksdd_fold*/`.
PCA improves image ranking with more examples in this experiment. AUPRO
decreases slightly from four to eight shots. The result covers one product type
and uses handcrafted features. It cannot establish cross-product generalization
or reproduce the published DINOv2 scores.

## Limitations

Resizing can erase small defects. A global subspace may miss position-dependent
anomalies. The current runner evaluates categories independently and does not
establish cross-product transfer. AUPRO uses sampled thresholds and should be
checked against an established evaluator. WinCLIP comparison remains outstanding.

## References

- [Lendering et al., SubspaceAD, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Lendering_SubspaceAD_Training-Free_Few-Shot_Anomaly_Detection_via_Subspace_Modeling_CVPR_2026_paper.html)
- [Official SubspaceAD implementation](https://github.com/CLendering/SubspaceAD)
- [Jeong et al., WinCLIP](https://arxiv.org/abs/2303.14814)
- [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad)
