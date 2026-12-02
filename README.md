# Modeling Speech-in-Noise Performance Using an Auditory Nerve Manifold

Code and results for the paper *Modeling Speech-in-Noise Performance Using an Auditory-Nerve Manifold*
(Cheema, Maison and Puria; [bioRxiv preprint](https://doi.org/10.64898/2026.11.26.769579), under review at npj Acoustics): auditory-nerve simulations of 94 listeners, a shared autoencoder of the simulated
neurograms, a decision-noise read-out of consonant identity, and every figure and table of the manuscript.

Auditory-nerve responses to the 20 tokens of the quick vowel–consonant–vowel test (qVCV, in noise) were simulated for
every listener under three peripheral conditions (50 characteristic frequencies, mean-rate neurograms):

| Condition | Simulated periphery |
|---|---|
| `NO_CND` | audiometric (outer/inner hair-cell) loss only |
| `CND_LS_MS` | + age-scaled loss of low- and medium-spontaneous-rate fibers |
| `CND_all` | + age-scaled loss of all fiber types |

A convolutional autoencoder shared across the three conditions compresses each neurogram into a 16-d code. Consonants
are read out by four classifiers (XGBoost, random forest, SVM, logistic regression) through **listener-independent
Gaussian decision noise** added to the code (SD σ, also used during autoencoder training). σ is matched per condition to
the human group-mean accuracy (0.60 / 0.60 / 0.45). Every listener is predicted by networks and classifiers that never saw
them (five PTA-stratified listener folds), and the model is compared with each listener's accuracy and confusion matrix.

## Repository layout

```
├── BEZ2018a_python/              auditory-nerve model (Python BEZ2018a) and the simulation scripts of the paper
│   └── o2/                       50-CF simulations, local or Slurm (see BEZ2018a_python/o2/README.md)
├── src/cndcc/                    analysis package
│   ├── paths.py                  repository-relative data / results locations
│   ├── ae50.py                   neurogram cache, listener folds, autoencoder training utilities
│   ├── analysis.py               loaders, confusion-matrix measures, statistics, plotting style
│   ├── error_measures.py         error-pattern measures and phonetic features (Fig 2)
│   └── methods_figure.py         methods schematic (Fig 4)
├── notebooks/
│   ├── 01_train_autoencoders_coarse_sigma.ipynb   shared autoencoder, σ = 0, 0.25, 0.5, 1 (seed 42)
│   ├── 02_train_autoencoders_fine_sigma.ipynb     σ = 0.40–0.75 × seeds 42 / 1 / 2, read-out, accuracy-matched σ
│   ├── 03_paper_figures.ipynb                     every figure and statistic of the paper (Figs 1–4, Supplementary Figs 1–16)
│   └── 04_architecture_search.ipynb               candidate architectures of the shared autoencoder (Supplementary Table 1)
├── scripts/
│   ├── build_neurogram_cache.py  mean-rate neurogram cache from the raw simulation files
│   ├── classify_coarse_sigma.py  decision-noise read-out of the notebook-01 networks
│   ├── architecture_tables.py    Supplementary Tables 1–2 (architecture search, layers of the selected network)
│   └── build_figures_notebook.py regenerates notebooks/03_paper_figures.ipynb (its source)
├── data/                         inputs (see data/README.md)
├── figures/                      every figure of the paper as .pdf, .svg and .png (1000 dpi)
├── results/                      trained networks, codes, classifier outputs, tables (see results/README.md)
├── assets/                       ear illustration for Fig 4 (not redistributed, see below)
├── fonts/                        optional Helvetica .ttf files for the figure style (not redistributed)
└── environment.yml / requirements.txt
```

## Set-up

```bash
conda env create -f environment.yml
conda activate cndcc
```

(or `pip install -r requirements.txt` in Python 3.10). Tested with Python 3.10, PyTorch 2.5 (CPU or Apple MPS),
scikit-learn 1.7, XGBoost 3.2. On macOS, `torch` is imported before scikit-learn / XGBoost in every entry point to avoid
an OpenMP clash. The simulations need the `bez2018a` package (`pip install -e "BEZ2018a_python[project]"`; numpy, scipy,
numba).

## Data and trained networks

The repository includes the inputs of every analysis: the mean-rate neurogram cache (`data/neurograms_wu50_cache/`), the
human data (`data/human/`), the listener folds (`data/folds/`) and the ideal-periphery neurograms
(`data/neurograms_wu50_raw/50_CFs_wu_ideal_NH/`). The raw simulations of the three conditions, the trained networks and
the qVCV stimuli are archived on Zenodo: **<ZENODO DOI LINK>**.
Download the archives and unzip each one **in the repository root**; they unpack into the folders below.

| Archive | Unpacks to | Size | Needed for |
|---|---|---|---|
| `cndcc_trained_networks.zip` | `results/autoencoders_coarse_sigma/`, `results/autoencoders_fine_sigma/` | ≈ 0.8 GB | figures without retraining |
| `cndcc_stimuli.zip` | `data/stimuli/`, `BEZ2018a_python/o2/data/stimuli/` (noise-padded tokens of the simulations) | ≈ 6 MB | Fig 4; simulations |
| `cndcc_neurograms_CND_all.zip` | `data/neurograms_wu50_raw/50_CFs_wu_CND_all/` | ≈ 3.7 GB | Fig 4; rebuilding the cache |
| `cndcc_neurograms_CND_LS_MS.zip`, `cndcc_neurograms_NO_CND.zip` | `data/neurograms_wu50_raw/50_CFs_wu_<condition>/` | ≈ 4 GB each | rebuilding the cache |

```bash
cd an-manifold-speech-in-noise
for f in ~/Downloads/cndcc_*.zip; do unzip -q "$f"; done
```

The networks can be retrained from the repository alone (notebooks 01, 02 and 04). Every figure and table except Fig 4 can
be reproduced from the repository and `cndcc_trained_networks.zip`; Fig 4 also needs `cndcc_stimuli.zip` and
`cndcc_neurograms_CND_all.zip` (it reads the listeners' ages and fiber loss from the CND_all files). The NO_CND and
CND_LS_MS archives are only needed to rebuild the neurogram cache.

## Reproducing the paper

With the downloaded networks and classifier outputs, the figures can be reproduced directly (about 2 min on an
Apple-silicon laptop):

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/03_paper_figures.ipynb
```

Every step, from the simulations to the figures:

0. **Simulations** (optional; the raw neurograms are in the Zenodo archives, `data/neurograms_wu50_raw/`): `BEZ2018a_python/o2/run_task_wu.py`,
   one task per listener × token (1,880 tasks, about 1 min each with 8 processes, or a Slurm array). Then
   `python scripts/build_neurogram_cache.py --overwrite` rebuilds the mean-rate cache in `data/neurograms_wu50_cache/`.
1. `notebooks/01_train_autoencoders_coarse_sigma.ipynb` — 4 σ × 5 folds.
2. `python scripts/classify_coarse_sigma.py` — confusion matrices for σ = 0, 0.25, 0.5, 1 (about 5 min).
3. `notebooks/02_train_autoencoders_fine_sigma.ipynb` — 8 σ × 3 seeds × 5 folds and their read-out; writes
   `accuracy_matched.csv`, the σ per condition used by notebook 03.
4. `notebooks/04_architecture_search.ipynb` — the candidate architectures of Supplementary Table 1 (σ = 0, five folds; a05 is taken
   from notebook 01), then `python scripts/architecture_tables.py` — Supplementary Tables 1–2.
5. `notebooks/03_paper_figures.ipynb` — all figures and tables.

Steps 1, 3 and 4 are resumable: networks and classifications whose results exist are loaded, not recomputed. To retrain,
delete `results/autoencoders_coarse_sigma/sigma*/` and `results/autoencoders_fine_sigma/seed*/` (and
`results/autoencoders_fine_sigma/classification/`), or the `a*_fold*.json` logs in `results/architecture_search_shared/`
(except a05's, which come from notebook 01). Training all networks takes a few hours on an Apple-silicon laptop
(about 0.75 min per network). With the shipped networks, steps 1–5 run in a few minutes and reproduce every table exactly.

## Figures

All figures follow the Nature figure specifications: Helvetica (Arial only for the arrow glyphs Helvetica lacks), all
text 5–7 pt, panel labels 8 pt bold lowercase, 183 mm wide and at most 170 mm high, fonts embedded as TrueType.

| File | Figure (Suppl. = Supplementary Figure) |
|---|---|
| `Fig1_accuracy_MAE_and_actual_vs_predicted` | 1: MAE per classifier × condition; predicted vs actual accuracy |
| `Fig2_error_patterns` | 2: pooled human and model matrices, every confusion, error-type profile, pooled and individual error-pattern JS |
| `Fig3_code_geometry` | 3: LDA of the 16-d codes, colored by consonant, test SNR and PTA |
| `Fig4_methods_schematic` | 4: simulation and modeling pipeline |
| `FigA1_actual_vs_predicted_all_classifiers` | Suppl. 1: predicted vs actual accuracy for every classifier |
| `FigA2{a–e}_noise_grid_<classifier>` | Suppl. 2–6: predicted vs actual accuracy at every decision-noise level |
| `FigA3_pooled_confusion_matrices` | Suppl. 7: pooled matrices of all three conditions |
| `FigA4_confusion_matrices_common_sigma` | Suppl. 8: pooled matrices at a common σ = 0.45 |
| `FigA5_random_embedding_control` | Suppl. 9: control, random codes |
| `FigA6_listener_shuffle_permutation` | Suppl. 10: control, listener-shuffle permutation |
| `FigA7_noise_sweep_summary` | Suppl. 11: agreement with listeners across decision-noise levels |
| `FigA8_embeddings_with_noise` | Suppl. 12: codes with decision noise, predictions vs PTA and age (accuracy-matched σ) |
| `FigA9_embeddings_with_noise_common_sigma` | Suppl. 13: as Suppl. 12 at σ = 0.45 |
| `FigA10_dimension_importance_separability` | Suppl. 14: dimension importance and consonant separability |
| `FigA11_within_class_distances` | Suppl. 15: within- and between-consonant distances of the code, without and with decision noise |
| `FigA12_within_class_distances_per_consonant` | Suppl. 16: the same per presented consonant, with accuracy and most frequent confusions |

## Protocol summary

* **Simulations:** Python port of the BEZ2018a auditory-periphery model; 50 CFs (125 Hz–16 kHz); 29,998 fibers
  distributed along the cochlea after Wu et al. (2019), LS:MS:HS = 24:24:52; each listener's audiogram fitted as OHC/IHC
  loss; age-scaled fiber loss of 0.67 %/year (CF ≤ 1 kHz) and 0.83 %/year (CF ≥ 1.4 kHz); mean-rate neurograms
  (187 time bins), fiber types summed.
* **Autoencoder** (`a05`): 3 convolutional stages (32-64-128 channels, kernel 4, stride 2, batch norm, sigmoid) → linear
  → 16-d code → batch norm without learnable parameters (unit variance per dimension); decoder mirrors the encoder.
  Input: neurograms divided by the maximum over the fold's training listeners, clipped at 1.5, zero-padded to 64 × 192.
  Loss: MSE on the 50 × 187 data region; Adam (1e-3, batch 64, ≤ 200 epochs), early stopping on the clean
  reconstruction error of inner-validation listeners (15 % of the training listeners, PTA-stratified, patience 12).
  During training, Gaussian noise of SD σ is added to the code before the decoder.
* **Read-out:** classifiers (fixed settings: LR C = 1; RF 50 trees; SVM RBF C = 1, γ = scale; XGBoost 150 trees,
  learning rate 0.05, depth 6) are trained on 5 noisy copies (z + σε) of every training token with the true consonant
  labels; every held-out token receives fresh noise draws. Per-listener confusion matrices sum 10 refits on
  listener-bootstrap resamples of the training listeners × 2 draws per token (400 decisions per listener and classifier),
  and the three seeds where available.
* **Evaluation:** per-listener accuracy (MAE, r, ρ, R² about the identity line), pooled and individual confusion matrices
  (Jensen–Shannon divergence of the error pattern), with Friedman, Wilcoxon signed-rank, sign-flip permutation and
  listener-bootstrap tests (Holm), and two controls (random codes, listener shuffle).

## Not included

* The 20 qVCV tokens (`data/stimuli/`, `BEZ2018a_python/o2/data/stimuli/`) are Boys Town National Research Hospital test
  materials and are not redistributed here (see "Data and trained networks").
* `assets/ear_illustration.jpeg` (Fig 4a) and `fonts/*.ttf` (Helvetica) are not redistributed. Without the fonts,
  matplotlib falls back to its default font; Fig 4 needs an image at `assets/ear_illustration.jpeg`.
* The networks of the architecture search (Supplementary Table 1) are not shipped, only their training logs
  (`results/architecture_search_shared/`); notebook 04 retrains them (about 45 networks).

## Data availability and sharing

The neurogram cache and human data are in this repository; the raw neurograms and trained networks (about 13 GB) are
archived on Zenodo (see "Data and trained networks"). The raw behavioral data (qVCV consonant-confusion measurements and
participant demographics), collected at Boys Town National Research Hospital, are publicly available at
https://doi.org/10.5281/zenodo.23090549 (Neely, 2026).

## Citation and license

If you use this code, please cite the paper (preprint; under review at *npj Acoustics*):

> Cheema, A. J., Maison, S., and Puria, S. (2026). Modeling speech-in-noise performance using an auditory-nerve manifold.
> *bioRxiv* 2026.11.26.769579. https://doi.org/10.64898/2026.11.26.769579

```bibtex
@article {Cheema2026.11.26.769579,
	author = {Cheema, Ahsan Jamal and Maison, St{\'e}phane and Puria, Sunil},
	title = {Modeling Speech-in-Noise Performance Using an Auditory-Nerve Manifold},
	elocation-id = {2026.11.26.769579},
	year = {2026},
	doi = {10.64898/2026.11.26.769579},
	publisher = {Cold Spring Harbor Laboratory},
	URL = {https://www.biorxiv.org/content/early/2026/11/27/2026.11.26.769579},
	eprint = {https://www.biorxiv.org/content/early/2026/11/27/2026.11.26.769579.full.pdf},
	journal = {bioRxiv}
}
```

The code in `src/`, `scripts/` and `notebooks/` is released under the MIT License (see `LICENSE`). The BEZ2018a model
is by Bruce, Erfani and Zilany (2018); `BEZ2018a_python/` is a Python port of their MATLAB/C code, and
`BEZ2018a_python/README.md` lists the papers to cite.
