"""Tables A1-A2 of the paper: the architecture search and the layers of the selected autoencoder.

1. results/tables/architecture_search_shared.csv (Table A1) - candidate architectures trained exactly like the final model
   (one autoencoder for all three conditions, all five folds, no latent noise): mean +- s.d. over folds; per fold in
   architecture_search_shared_folds.csv. Source: the search logs in results/architecture_search_shared/*.json.
2. results/tables/final_network_training.csv  - the shared a05 networks used in the paper (accuracy-matched sigma 0.45
   and 0.60; 5 folds x 3 initializations): training and inner-validation MSE at the best epoch, epochs, and the
   variance of the held-out neurograms explained by the reconstruction (R2) per condition.
3. results/tables/network_layers.csv (Table A2) - every operation of the a05 autoencoder with its output shape and number
   of parameters.
Usage:  python scripts/architecture_tables.py
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from cndcc import ae50, paths  # noqa: E402

CONDS = ["NO_CND", "CND_LS_MS", "CND_all"]
OUT = paths.TABLES

# ------------------------------------------------------------------------------------------- 1. shared-autoencoder search (Table A1)
# the architectures trained exactly as the final model (one network for all three conditions, every outer fold),
# without noise in the latent code (sigma = 0); logs in results/architecture_search_shared/*.json
rows = []
for f in sorted(glob.glob(os.path.join(paths.RESULTS, "architecture_search_shared", "*.json"))):
    d = json.load(open(f))
    b_ = d["best_epoch"]
    rows.append(dict(arch=f"a{d['arch']:02d}", latent_dim=d["latent_dim"],
                     encoder_channels="-".join(map(str, d["enc_channels"])), n_params=d["n_params"], fold=d["fold"],
                     train_mse=d["train_mse"][b_], inner_val_mse=d["val_mse"][b_], best_epoch=b_ + 1,
                     epochs_run=d["epochs_run"], **{f"heldout_R2_{c}": d[f"heldout_r2_{c}"] for c in CONDS}))
SHARED_FOLDS = pd.DataFrame(rows)
SHARED_FOLDS.to_csv(os.path.join(OUT, "architecture_search_shared_folds.csv"), index=False)
SHARED = SHARED_FOLDS.groupby(["arch", "latent_dim", "encoder_channels", "n_params"]).agg(
    train_mse=("train_mse", "mean"), train_mse_sd=("train_mse", "std"), inner_val_mse=("inner_val_mse", "mean"),
    inner_val_mse_sd=("inner_val_mse", "std"), best_epoch=("best_epoch", "mean"), best_epoch_sd=("best_epoch", "std"),
    **{f"heldout_R2_{c}": (f"heldout_R2_{c}", "mean") for c in CONDS}).reset_index()
SHARED["heldout_R2_mean"] = SHARED[[f"heldout_R2_{c}" for c in CONDS]].mean(1)
SHARED["rank_inner_val"] = SHARED.inner_val_mse.rank().astype(int)
SHARED.to_csv(os.path.join(OUT, "architecture_search_shared.csv"), index=False)

# ------------------------------------------------------------------------------------------- 2. final networks
summ = pd.read_csv(os.path.join(paths.AE_FINE, "training_summary.csv"))
rows = []
for sigma in (0.45, 0.60):
    for f in sorted(glob.glob(os.path.join(paths.AE_FINE, "seed*", f"sigma{sigma:g}", "folds", "*.json"))):
        d = json.load(open(f))
        b = d["best_epoch"]
        r = summ[(summ.seed == d["seed"]) & np.isclose(summ.sigma, sigma) & (summ.fold == d["fold"])].iloc[0]
        rows.append(dict(sigma=sigma, seed=d["seed"], fold=d["fold"], train_mse=d["train_mse"][b],
                         inner_val_mse=d["val_mse"][b], best_epoch=b + 1, epochs_run=d["epochs_run"],
                         **{f"heldout_R2_{c}": r[f"r2_clean_{c}"] for c in CONDS}))
FINAL = pd.DataFrame(rows)
FINAL.to_csv(os.path.join(OUT, "final_network_training.csv"), index=False)

# ------------------------------------------------------------------------------------------- 3. layer table (a05, Table A2)
LAT, ENC = ae50.ARCH_SPACE[5]
H, W = ae50.PAD["MR"]


class AE(nn.Module):                     # identical layers to the training notebooks (NoisyBottleneckAE)
    def __init__(self):
        super().__init__()
        layers, cin = [], 1
        for c in ENC:
            layers += [nn.Conv2d(cin, c, 4, 2, 1), nn.BatchNorm2d(c), nn.Sigmoid()]
            cin = c
        self.encoder = nn.Sequential(*layers)
        sh = (ENC[-1], H // 2 ** len(ENC), W // 2 ** len(ENC))
        n = int(np.prod(sh))
        self.flatten = nn.Flatten(1)
        self.to_latent, self.norm = nn.Linear(n, LAT), nn.BatchNorm1d(LAT, affine=False)
        self.from_latent = nn.Linear(LAT, n)
        dec, ch = [nn.Unflatten(1, sh)], list(ENC)[::-1]
        for i in range(len(ch) - 1):
            dec += [nn.ConvTranspose2d(ch[i], ch[i + 1], 4, 2, 1), nn.BatchNorm2d(ch[i + 1]), nn.Sigmoid()]
        dec += [nn.ConvTranspose2d(ch[-1], 1, 4, 2, 1), nn.Sigmoid()]
        self.decoder = nn.Sequential(*dec)

    def forward(self, x):
        return self.decoder(self.from_latent(self.norm(self.to_latent(self.flatten(self.encoder(x))))))


net = AE().eval()
shapes = []
mods = [("Encoder", m) for m in net.encoder] + [("Encoder", net.flatten), ("Bottleneck", net.to_latent),
                                                ("Bottleneck", net.norm), ("Decoder", net.from_latent)] + \
       [("Decoder", m) for m in net.decoder]
hooks = [m.register_forward_hook(lambda mod, i, o, blk=blk: shapes.append((blk, mod, tuple(o.shape[1:]))))
         for blk, m in mods]
with torch.no_grad():
    net(torch.zeros(2, 1, H, W))
for h in hooks:
    h.remove()


def describe(m):
    if isinstance(m, nn.Conv2d):
        return f"Conv2d, {m.in_channels}→{m.out_channels} channels, kernel 4×4, stride 2, padding 1"
    if isinstance(m, nn.ConvTranspose2d):
        return f"ConvTranspose2d, {m.in_channels}→{m.out_channels} channels, kernel 4×4, stride 2, padding 1"
    if isinstance(m, nn.BatchNorm2d):
        return "Batch normalization (2-D)"
    if isinstance(m, nn.BatchNorm1d):
        return "Batch normalization (1-D), no learnable scale or shift"
    if isinstance(m, nn.Sigmoid):
        return "Sigmoid"
    if isinstance(m, nn.Linear):
        return f"Linear, {m.in_features}→{m.out_features}"
    if isinstance(m, nn.Flatten):
        return "Flatten"
    if isinstance(m, nn.Unflatten):
        return "Reshape"
    return type(m).__name__


LAYERS = pd.DataFrame([dict(block=blk, operation=describe(m), output_shape="×".join(map(str, s)),
                            parameters=sum(p.numel() for p in m.parameters())) for blk, m, s in shapes])
LAYERS.insert(0, "step", range(1, len(LAYERS) + 1))
LAYERS = pd.concat([pd.DataFrame([dict(step=0, block="Input", operation="Mean-rate neurogram, zero-padded",
                                       output_shape=f"1×{H}×{W}", parameters=0)]), LAYERS], ignore_index=True)
LAYERS.to_csv(os.path.join(OUT, "network_layers.csv"), index=False)
print("total parameters:", LAYERS.parameters.sum())
print(SHARED.round(6).to_string(index=False))
print(FINAL.groupby("sigma").agg(["mean", "std"]).round(6).to_string())
print(LAYERS.to_string(index=False))
