# Image-level and lesion-aware splitting in dermoscopy classification

This repository contains the code for comparing two training and validation protocols on HAM10000. Both protocols use the same held-out test lesions. The experiment covers seven configurations, two splits and three training seeds (42 runs). The lesion-aware split is fixed across seeds.

## Request the experimental results

The original run records, predictions, split files, logs, checkpoints and figures are not distributed in this repository. To request experimental results, email the corresponding author, Muhammad Rizqi Sholahuddin, at [muhammad.rizqi@polban.ac.id](mailto:muhammad.rizqi@polban.ac.id). Please specify the configurations, seeds and files you need. Obtain dataset images and metadata from the providers below.

## Set up the environment

Run all commands from the repository root. The reference environment used Windows 11, Python 3.11.9, PyTorch 2.3.0 and CUDA 12.1. Training requires a CUDA-capable NVIDIA GPU and a compatible driver. The ImageNet configurations download pretrained weights on first use.

```powershell
powershell -ExecutionPolicy Bypass -File setup_env.ps1
$py = '.\.venv\Scripts\python.exe'
& $py scripts/33_leakage_v2.py run --dry-run
& $py scripts/33_leakage_v2.py status
```

The setup script creates a virtual environment and installs the dependencies. In a new PowerShell session, set `$py` again. The dry run lists the planned jobs without loading data or training. A fresh checkout should show 42 pending jobs.

## Obtain and prepare the data

1. Download the [ISIC 2018 Task 3 training images and ground truth](https://challenge.isic-archive.com/data/) using the first command below. If necessary, manually extract both archives under `data/raw/` using their original directory names.
2. Download `HAM10000_metadata.csv` from [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T) and place it directly in `data/raw/`. The lesion identifiers must cover every image. Follow the providers' CC BY-NC 4.0 terms and attribution requirements.
3. Run preprocessing and the split audit. The audit checks the locked test set (1,004 images from 748 lesions), creates the image-level splits and checks for shared test images and lesions.

```powershell
& $py scripts/02_download_isic.py
# Place HAM10000_metadata.csv in data/raw/ before continuing.
& $py scripts/03_preprocess.py --source isic2018
& $py scripts/33_leakage_v2.py audit
```

Proceed only after `AUDIT PASSED`. In file names, `clean` denotes lesion-aware splitting and `leaked` denotes image-level splitting within the non-test pool.

## Train and evaluate

```powershell
& $py scripts/33_leakage_v2.py run --smoke --configs mnv3_scratch edge --seeds 42
& $py scripts/33_leakage_v2.py run --stop-on-fail
& $py scripts/33_leakage_v2.py status
```

Smoke-test records are separate from full runs. Rerunning the full command resumes from completed JSON records under `results/leak_v2/runs/`. Use a new checkout for an independent run, particularly after changing the data or configuration. Exact scores may vary with hardware and nondeterministic GPU operations.

## Analyse your runs

After all 42 runs finish, generate statistics, validation subgroups, figures and optional latency measurements from your own outputs.

```powershell
& $py scripts/34_revision_stats.py
& $py scripts/45_validation_strata.py
& $py scripts/35_figures.py
& $py scripts/13b_bench_rev.py
```

The statistics are written under `results/leak_v2/`, subgroup estimates and plots under `results/rev/`, and benchmark measurements to `results/bench_rev.json`. The benchmark needs the seven local seed-42 lesion-aware checkpoints. The earlier exploratory pruning experiment is outside this 42-run workflow. Its figure is skipped without the separate legacy files.

## License

The code is distributed under the [MIT License](LICENSE). The dataset providers retain their own terms. The dataset and experimental outputs are excluded from version control.
