# Data

| Path | Content |
|---|---|
| `neurograms_wu50_cache/{NO_CND,CND_LS_MS,CND_all}_MR.npy` | mean-rate neurograms, float32, shape (1880, 50, 187): 94 listeners × 20 tokens (10 consonants × 2 talkers), 50 CFs × 187 time bins; low-, medium- and high-spontaneous-rate fibers summed |
| `neurograms_wu50_cache/*_meta.csv` | one row per neurogram: `subject, label, talker, token_key, file, pta, age, fibers_total` (rows identical across conditions) |
| `human/qvcv_ccm.mat` | human confusion matrices: `uids` (listener IDs), `ccms` (94 × 10 × 11 counts; 11th column = "other" responses, dropped in all analyses), `ucns`, `ursp` |
| `human/QVC_Combined.mat` | trial-level responses; rows 2i and 2i+1 of `T_Combined` are the two test sessions of listener `ID[i]` (10 trials per consonant each; they sum to `qvcv_ccm`) |
| `human/groups.csv` | hearing class (Normal / Slight / Mild / Moderate) and test-ear PTA (1, 2, 4 kHz) per listener |
| `human/audiograms.csv` | audiogram (0.25–8 kHz, dB HL) and hearing class per listener (methods figure) |
| `stimuli/*.wav` | the 20 qVCV tokens (10 consonants × 2 talkers) at their test SNRs |
| `folds/outer_folds.csv` | the five PTA-stratified listener folds (18–19 held-out listeners each) used by every analysis |
| `neurograms_wu50_raw/50_CFs_wu_ideal_NH/NH_ideal/` | ideal periphery (0 dB HL, no CND), used for the methods-figure example |
| `neurograms_wu50_raw/50_CFs_wu_{condition}/<listener>/VCV_<consonant>_<talker>_<SNR>_<SPL>_neurogram_data.mat` | raw auditory-periphery simulations (≈ 11.7 GB; 94 listeners × 20 tokens per condition): mean-rate and fine-timing neurograms per fiber type (LS / MS / HS), PTA, age, number of fibers. The cache above is built from these with `scripts/build_neurogram_cache.py` (identical arrays). |
