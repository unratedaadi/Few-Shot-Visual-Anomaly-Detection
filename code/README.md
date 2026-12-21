# Implementation

Install Python 3.10 or newer and run `pip install -e '.[dev]'` from this directory.
The first feature extraction downloads DINOv2 from the official PyTorch Hub repository.
Review upstream model terms before deployment. Network access is required for that step.

Obtain MVTec AD from its provider and review its license. Expected layout is
`CATEGORY/train/good/*.png`, `CATEGORY/test/DEFECT/*.png` and
`CATEGORY/ground_truth/DEFECT/*_mask.png`.
JPEG and BMP inputs and masks named `STEM.png` are also supported. The existing
Project 1 KSDD fold can be evaluated by pointing the root at its parent directory
and the category at the fold directory name.

Run `subspace-eval /path/to/mvtec bottle --shots 1 --output ../research/results/bottle-1`.
Run `bash scripts/run_sweep.sh /path/to/mvtec bottle ../research/results` for three
seeds at 1, 2, 4 and 8 shots. Summarize with `python scripts/summarize.py ../research/results`.
Use a separate output directory for every experiment.

Run `pytest` for unit tests. The default extractor uses DINOv2 ViT-B/14 final patch
tokens. PCA rank defaults to 32. Images are resized to 448 square and scores are
bilinearly upsampled and Gaussian smoothed. Image score is the maximum map value.
This implementation is a simplified reproduction and differs from the authors' code.
AUPRO is an approximate threshold-sampled integral up to FPR 0.3.

The sweep compares PCA with a nearest-normal-patch baseline using the same
support images and DINOv2 features. Use `--method nearest` for a single baseline
run. WinCLIP integration and cross-product transfer remain outstanding.
