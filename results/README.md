# Results

## `autoencoders_coarse_sigma/` (notebook 01, seed 42)
* `sigma{σ}/weights/*.pt` — trained networks (one per outer fold), with the fold's normalization constant; σ = 0, 0.25, 0.5, 1.
* `sigma{σ}/folds/*.json` — training log per fold (epochs, best epoch, held-out reconstruction R²).
* `sigma{σ}/{condition}/MR/latents/*_fold{k}.npz` — clean 16-d codes of the fold's training and held-out listeners
  (`latent_train/val`, `subject_*`, `label_*`, `token_key_*`, `talker_*`, `pta_*`, `age_*`).
* `confusions/per_listener_cms.pkl` — per-listener confusion matrices (`scripts/classify_coarse_sigma.py`):
  `{"SINGLE"|"BOOT": {(σ, readout, classifier, condition): {listener: 10×10}}}` for σ = 0 (clean), 0.25, 0.5, 1.

## `autoencoders_fine_sigma/` (notebook 02)
* `seed{42,1,2}/sigma{σ}/…` — networks, fold logs and latents as above, σ = 0.40–0.75 (seed 42 at σ = 0.5 is reused
  from the coarse run).
* `classification/seed{s}_sigma{σ}.pkl` — `{"SINGLE"|"BOOT": {(classifier, condition): {listener: 10×10}}}`.
* `accuracy_matched.csv` — σ per condition whose group-mean accuracy is closest to the human mean (0.60 / 0.60 / 0.45).
* `training_summary.csv` — epochs and held-out reconstruction R² of every network (final_network_training.csv).
* `human_alignment*.csv`, `per_listener_predicted_accuracy.csv` — notebook-02 summaries used for the accuracy matching.

## `architecture_search_shared/`
Training logs of the candidate architectures of Supplementary Table 1 (notebook 04: one shared autoencoder per fold, no noise in the
code; a05's logs are copied from notebook 01), read by `scripts/architecture_tables.py`. `training_summary.csv`: epochs and
held-out reconstruction R² per architecture and fold. Retrained networks go to `networks/` (not shipped).

## `tables/` (notebook 03 and `scripts/architecture_tables.py`)
Every number and test shown in the figures and Supplementary Tables 1–2 (the figures themselves are in `<repo>/figures/`).
