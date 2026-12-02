"""Data, folds and autoencoder training utilities for the 50-CF neurograms (mean rate, MR; fine timing, FT).

Used by notebooks/01_* and 02_* (autoencoder training) and by cndcc.analysis. Contents:
    build_cache(cond)        read every .mat of one condition once -> data/neurograms_wu50_cache/{cond}_MR.npy (+ FT), meta csv
    load_cache(cond, kind)   (X, meta); X is (n, 50, 187) for MR or (n, 50, 3723) for FT, summed LS + MS + HS fibers
    outer_folds()            the 5 PTA-stratified listener folds (data/folds/outer_folds.csv)
    inner_split(...)         PTA-stratified inner validation listeners inside an outer training set
    make_net(...)            same network family as ae_model.py: conv (k4, s2, p1) + BatchNorm + sigmoid per encoder layer,
                             linear bottleneck, mirrored transposed convs + BatchNorm + sigmoid, final transposed conv + sigmoid
    train_one(...)           one run, early stopping on the inner validation listeners, best epoch restored
    encode / recon_errors    latents and per-sample errors
    save_checkpoint / load_ae50

Input: scaled with one scalar per condition x kind x outer fold (the maximum over that fold's training listeners) and
zero-padded: CF rows 0-49 hold the data, rows 50-63 are zero, and the time axis is padded on the right. MR -> 64 x 192,
FT -> 64 x 3744, so that up to 5 stride-2 layers divide evenly. The loss and every reported error use only the real
50 x n_time region. Target = input (autoencoder).
"""
import glob
import json
import os
import re
import time

import numpy as np
import pandas as pd

from . import paths

RAW = paths.RAW_NEUROGRAMS
CACHE = paths.NEUROGRAM_CACHE

N_CF = 50
N_T = {"MR": 187, "FT": 3723}
PAD = {"MR": (64, 192), "FT": (64, 3744)}
LABELS = ["aba", "ada", "aga", "aka", "ana", "asa", "asha", "ata", "ava", "aza"]

# the 11-architecture grid of the wu128 same-size search: (latent_dim, encoder channels)
ARCH_SPACE = [(2, [16, 32, 64, 128]), (4, [16, 32]), (4, [32, 64, 128, 256, 256]), (8, [16, 32, 64]),
              (8, [32, 64, 128, 256]), (16, [32, 64, 128]), (16, [32, 64, 128, 256]), (16, [32, 64, 128, 256, 512]),
              (16, [32, 64]), (32, [32, 64, 128, 256]), (64, [32, 64, 128, 256, 256])]


def arch_name(a):
    lat, enc = ARCH_SPACE[a]
    return f"a{a:02d}_lat{lat}_enc{'-'.join(map(str, enc))}"


_NAME = re.compile(r"VCV_(a[a-z]+a)_(\d)_[^/]*_neurogram_data\.mat$")


# ------------------------------------------------------------------------------------------------ data cache
def _read_one(path):
    import scipy.io
    keys = [f"neurogram_{k}_{f}" for k in ("mr", "ft") for f in ("LS", "MS", "HS")] + ["PTA", "age", "fibers_total"]
    d = scipy.io.loadmat(path, variable_names=keys)
    mr = (d["neurogram_mr_LS"] + d["neurogram_mr_MS"] + d["neurogram_mr_HS"]).astype(np.float32)
    ft = (d["neurogram_ft_LS"] + d["neurogram_ft_MS"] + d["neurogram_ft_HS"]).astype(np.float32)
    return mr, ft, float(d["PTA"].squeeze()), float(d["age"].squeeze()), int(d["fibers_total"].squeeze())


def cache_paths(cond):
    # reads the module-level CACHE at call time, so a notebook can point it elsewhere (e.g. a smoke-test folder)
    return (os.path.join(CACHE, f"{cond}_MR.npy"), os.path.join(CACHE, f"{cond}_FT.npy"),
            os.path.join(CACHE, f"{cond}_meta.csv"))


def build_cache(cond, n_jobs=-1, overwrite=False, subjects=None):
    """Read every .mat of one condition once; store MR (n, 50, 187) and FT (n, 50, 3723) float32 arrays + metadata.
    Only the MR arrays and the metadata are shipped with the repository (the FT arrays are not used)."""
    from joblib import Parallel, delayed
    pmr, pft, pmeta = cache_paths(cond)
    if all(os.path.exists(p) for p in (pmr, pmeta)) and not overwrite:      # shipped cache: MR + metadata
        return
    os.makedirs(CACHE, exist_ok=True)
    rows = []
    for f in sorted(glob.glob(os.path.join(RAW, f"50_CFs_wu_{cond}", "*", "*_neurogram_data.mat"))):
        subj = os.path.basename(os.path.dirname(f))
        if subjects is not None and subj not in subjects:
            continue
        m = _NAME.search(os.path.basename(f))
        if m is None:
            continue
        cons, talker = m.group(1), int(m.group(2))
        rows.append(dict(subject=subj, label=cons, talker=talker, token_key=f"{subj}_{cons}_t{talker}_r1",
                         file=os.path.relpath(f, RAW)))
    meta = pd.DataFrame(rows)
    t0 = time.time()
    out = Parallel(n_jobs=n_jobs, batch_size=16)(delayed(_read_one)(os.path.join(RAW, f)) for f in meta.file)
    MR = np.stack([o[0] for o in out])
    FT = np.stack([o[1] for o in out])
    meta["pta"], meta["age"], meta["fibers_total"] = zip(*[o[2:] for o in out])
    assert MR.shape[1:] == (N_CF, N_T["MR"]) and FT.shape[1:] == (N_CF, N_T["FT"]), (MR.shape, FT.shape)
    np.save(pmr, MR)
    np.save(pft, FT)
    meta.to_csv(pmeta, index=False)
    print(f"{cond}: {len(meta)} neurograms from {meta.subject.nunique()} listeners in {time.time() - t0:.0f} s")


def load_cache(cond, kind):
    pmr, pft, pmeta = cache_paths(cond)
    return np.load(pmr if kind == "MR" else pft, mmap_mode="r"), pd.read_csv(pmeta)


# ------------------------------------------------------------------------------------------------ folds
def outer_folds():
    """{fold: [held-out listeners]}: the 5 PTA-stratified listener folds used by every analysis (same as the earlier
    version of the approach), stored in data/folds/outer_folds.csv."""
    t = pd.read_csv(paths.FOLDS_CSV)
    return {int(k): sorted(g.subject.astype(str)) for k, g in t.groupby("fold")}


def inner_split(train_subjects, pta, frac=0.15, seed=0):
    """PTA-stratified inner validation listeners: sort by PTA, cut into blocks, draw one per block."""
    rng = np.random.default_rng(seed)
    s = sorted(train_subjects, key=lambda u: (pta[u], u))
    n_val = max(1, int(round(frac * len(s))))
    blocks = np.array_split(np.arange(len(s)), n_val)
    val = sorted(s[rng.choice(b)] for b in blocks)
    return sorted(set(s) - set(val)), val


# ------------------------------------------------------------------------------------------------ network
def _act(name):
    import torch.nn as nn
    return {"sigmoid": nn.Sigmoid, "leaky_relu": lambda: nn.LeakyReLU(0.01), "relu": nn.ReLU,
            "softplus": nn.Softplus, "linear": nn.Identity}[name]()


def make_net(enc_ch, latent_dim, in_shape, act="sigmoid", out_act="sigmoid"):
    """act: hidden-layer activation (sigmoid as in the paper models, or leaky_relu / relu); out_act: output activation
    (sigmoid for inputs scaled to [0, 1], linear for z-scored inputs)."""
    import torch.nn as nn

    class SameSizeAE(nn.Module):
        def __init__(self):
            super().__init__()
            H, W = in_shape
            layers, cin = [], 1
            for c in enc_ch:
                layers += [nn.Conv2d(cin, c, 4, 2, 1), nn.BatchNorm2d(c), _act(act)]
                cin = c
            self.encoder = nn.Sequential(*layers)
            sh = (enc_ch[-1], H // 2 ** len(enc_ch), W // 2 ** len(enc_ch))
            n = int(np.prod(sh))
            self.to_latent, self.from_latent = nn.Linear(n, latent_dim), nn.Linear(latent_dim, n)
            dec, ch = [nn.Unflatten(1, sh)], enc_ch[::-1]
            for i in range(len(ch) - 1):
                dec += [nn.ConvTranspose2d(ch[i], ch[i + 1], 4, 2, 1), nn.BatchNorm2d(ch[i + 1]), _act(act)]
            dec += [nn.ConvTranspose2d(ch[-1], 1, 4, 2, 1), _act(out_act)]
            self.decoder = nn.Sequential(*dec)

        def encode(self, x):
            return self.to_latent(self.encoder(x).flatten(1))

        def decode(self, z):
            return self.decoder(self.from_latent(z))

        def forward(self, x):
            return self.decode(self.encode(x))

    return SameSizeAE()


def n_params(arch, kind):
    lat, enc = ARCH_SPACE[arch]
    net = make_net(enc, lat, PAD[kind])
    return int(sum(p.numel() for p in net.parameters()))


def to_input(X, norm_max, kind, device=None):
    """(n, 50, n_time) raw -> (n, 1, 64, W) scaled with norm_max (clipped at 1.5), zero padded (torch tensor)."""
    import torch
    x = torch.zeros((len(X), 1) + PAD[kind], dtype=torch.float32)
    x[:, 0, :N_CF, :N_T[kind]] = torch.from_numpy(np.asarray(X, np.float32) / norm_max).clamp_(0, 1.5)
    return x.to(device) if device is not None else x


def cf_stats(X_list, sd_floor_frac=0.1):
    """Per-CF mean and SD over all samples and time bins of the given arrays (n, 50, n_time); SD floored at
    sd_floor_frac x the median SD so that near-silent CFs are not blown up."""
    s1 = sum(np.asarray(X, np.float64).sum(axis=(0, 2)) for X in X_list)
    s2 = sum((np.asarray(X, np.float64) ** 2).sum(axis=(0, 2)) for X in X_list)
    n = sum(X.shape[0] * X.shape[2] for X in X_list)
    mu = s1 / n
    sd = np.sqrt(np.maximum(s2 / n - mu ** 2, 0))
    return mu.astype(np.float32), np.maximum(sd, sd_floor_frac * np.median(sd)).astype(np.float32)


def to_input_raw(X, kind, device=None):
    """(n, 50, n_time) raw spikes/s -> (n, 1, 64, W), no scaling, zero padded (torch tensor)."""
    import torch
    x = torch.zeros((len(X), 1) + PAD[kind], dtype=torch.float32)
    x[:, 0, :N_CF, :N_T[kind]] = torch.from_numpy(np.asarray(X, np.float32))
    return x.to(device) if device is not None else x


def to_input_z(X, mu, sd, kind, device=None, clip=10.0):
    """(n, 50, n_time) raw -> (n, 1, 64, W) per-CF z-scores (clipped at +-clip), zero padded (torch tensor)."""
    import torch
    z = (np.asarray(X, np.float32) - mu[None, :, None]) / sd[None, :, None]
    x = torch.zeros((len(X), 1) + PAD[kind], dtype=torch.float32)
    x[:, 0, :N_CF, :N_T[kind]] = torch.from_numpy(np.clip(z, -clip, clip))
    return x.to(device) if device is not None else x


def pick_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ------------------------------------------------------------------------------------------------ training
def batch_loss(out, x, kind, loss="mse"):
    """Loss on the real 50 x n_time region. mse: mean squared error. cosine: 1 - mean cosine similarity between each
    input and its reconstruction (scale-invariant). pearson: the same after removing each neurogram's mean (also
    offset-invariant)."""
    import torch
    o, t = out[:, :, :N_CF, :N_T[kind]], x[:, :, :N_CF, :N_T[kind]]
    if loss == "mse":
        return ((o - t) ** 2).mean()
    o, t = o.flatten(1), t.flatten(1)
    if loss == "pearson":
        o, t = o - o.mean(1, keepdim=True), t - t.mean(1, keepdim=True)
    cos = (o * t).sum(1) / (o.norm(dim=1) * t.norm(dim=1) + 1e-8)
    return 1 - cos.mean()


def _eval_loss(net, X, kind, loss, bs=64):
    """mean of batch_loss over X (weighted by batch size)."""
    import torch
    net.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = X[i:i + bs]
            tot += float(batch_loss(net(xb), xb, kind, loss)) * len(xb)
            n += len(xb)
    return tot / n


def _eval_mse(net, X, kind, bs=64):
    """mean squared reconstruction error on the real 50 x n_time region (X: padded tensor on the device)."""
    import torch
    net.eval()
    se, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = X[i:i + bs]
            d = (net(xb) - xb)[:, :, :N_CF, :N_T[kind]]
            se += float((d ** 2).sum())
            n += d.numel()
    return se / n


def train_one(arch, kind, X_tr, X_va, device, epochs=200, patience=12, min_rel_delta=1e-3, lr=1e-3, batch_size=64,
              seed=42, verbose=True, print_every=10, act="sigmoid", out_act="sigmoid", loss="mse", net_fn=None):
    """Train one autoencoder on X_tr (padded tensor on the device; target = input). Early stopping on the inner
    validation listeners X_va: an epoch counts as an improvement only if the validation MSE drops by more than
    min_rel_delta (relative) below the best so far; stop after `patience` epochs without one. The best epoch's weights
    are restored."""
    import copy
    import torch
    latent_dim, enc_ch = ARCH_SPACE[arch]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    # net_fn: optional callable returning a custom network (e.g. ae50_decoders.make_custom); seeded the same way
    net = (net_fn() if net_fn is not None else make_net(enc_ch, latent_dim, PAD[kind], act, out_act)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    log = dict(train_mse=[], val_mse=[], seconds=[])
    best, best_state, best_epoch, wait = np.inf, None, -1, 0
    t_start = time.time()
    for ep in range(epochs):
        t0 = time.time()
        net.train()
        se, n = 0.0, 0
        idx = rng.permutation(len(X_tr))
        for i in range(0, len(idx), batch_size):
            bt = torch.from_numpy(idx[i:i + batch_size]).to(device)
            xb = X_tr[bt]
            lo = batch_loss(net(xb), xb, kind, loss)
            opt.zero_grad()
            lo.backward()
            opt.step()
            se += float(lo.detach()) * len(bt)
            n += len(bt)
        va = _eval_mse(net, X_va, kind) if loss == "mse" else _eval_loss(net, X_va, kind, loss)
        log["train_mse"].append(se / n)
        log["val_mse"].append(va)
        log["seconds"].append(time.time() - t0)
        if va < best * (1 - min_rel_delta):
            best, best_epoch, wait = va, ep, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in net.state_dict().items()})
        else:
            wait += 1
        if verbose and (ep < 2 or ep % print_every == 0 or wait >= patience):
            print(f"    epoch {ep:3d}  train {se / n:.3e}  inner-val {va:.3e}  ({time.time() - t0:.1f} s)"
                  + ("  *" if wait == 0 else ""))
        if wait >= patience:
            break
    net.load_state_dict(best_state)
    log.update(best_epoch=best_epoch, best_inner_val_mse=best, epochs_run=ep + 1, total_seconds=time.time() - t_start,
               arch=arch, kind=kind, latent_dim=latent_dim, enc_channels=enc_ch, act=act, out_act=out_act, loss=loss,
               n_params=int(sum(p.numel() for p in net.parameters())))
    return net.eval(), log


def encode(net, X, bs=128):
    import torch
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(net.encode(X[i:i + bs]).cpu().numpy())
    return np.concatenate(out)


def recon_errors(net, X, kind, bs=64):
    """per-sample MSE on the real region (numpy array)."""
    import torch
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = X[i:i + bs]
            d = (net(xb) - xb)[:, :, :N_CF, :N_T[kind]]
            out.append((d ** 2).mean(dim=(1, 2, 3)).cpu().numpy())
    return np.concatenate(out)


def reconstruct(net, X, kind, bs=64):
    """reconstructions cropped to the real region, in the scaled units (numpy)."""
    import torch
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(net(X[i:i + bs])[:, 0, :N_CF, :N_T[kind]].cpu().numpy())
    return np.concatenate(out)


def save_checkpoint(path, net, log, norm_max, extra=None):
    import torch
    kind = log["kind"]
    ck = dict(state_dict={k: v.cpu() for k, v in net.state_dict().items()}, model_class="SameSizeAE",
              enc_channels=log["enc_channels"], latent_dim=log["latent_dim"], in_shape=list(PAD[kind]),
              n_cf=N_CF, n_time=N_T[kind], kind=kind, norm_min=0.0, norm_max=float(norm_max),
              act=log.get("act", "sigmoid"), out_act=log.get("out_act", "sigmoid"))
    ck.update(extra or {})
    torch.save(ck, path)


def load_ae50(path, device="cpu"):
    """(network in eval mode, checkpoint dict) for a saved wu50 autoencoder."""
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = make_net(ck["enc_channels"], ck["latent_dim"], tuple(ck["in_shape"]), ck.get("act", "sigmoid"),
                   ck.get("out_act", "sigmoid"))
    net.load_state_dict(ck["state_dict"])
    return net.to(device).eval(), ck


def write_json(path, obj):
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
