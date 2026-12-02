"""Methods schematic (Nature format: Helvetica, text 5-7 pt, panel labels 8 pt bold, 183 mm wide, <= 170 mm high).

    a  speech token -> auditory-periphery model (listener parameters) -> mean-rate neurogram (0 dB HL, no CND)
    b  audiograms of the 94 listeners: normal hearing vs hearing loss, with group means
    c  auditory-nerve-fiber survival vs age (apical and basal cochlea), as used in the simulations
    d  fibers per CF in the healthy cochlea (0 dB HL, no CND), by spontaneous-rate type
    e  shared autoencoder (neurogram -> encoder -> 16-d code z -> decoder -> reconstruction)
    f  read-out: code + listener-independent embedding noise -> classifier -> consonant

Usage (from notebook 03):  from cndcc.methods_figure import make_methods_figure;  make_methods_figure(save_fn)
"""
import glob
import os

import numpy as np
import pandas as pd
import scipy.io as sio
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from scipy.io import wavfile

from . import paths


def _register_fonts():
    # Helvetica regular / bold / oblique faces (repository fonts/ folder, or unpacked from macOS Helvetica.ttc)
    from matplotlib import font_manager as fm
    for f in glob.glob(os.path.join(paths.FONTS, "*.ttf")):
        fm.fontManager.addfont(f)


_register_fonts()

MM = 1 / 25.4
FS_MIN, FS, FS_MAX = 5, 6, 7
LW = 0.75
W_MM, H_MM = 181.5, 142
TOKEN, TOKEN_LABEL = "VCV_aba_1", "/aba/"
EXAMPLE_AGE = 50
SIGMA = 0.45
AE_CKPT = os.path.join(paths.AE_FINE, "seed42", "sigma0.45", "weights", "a05_noisy_sigma0.45_seed42_fold1.pt")
IDEAL = ("ideal_NH", "NH_ideal")
GROUP_COLORS = {"Normal": "#86d549", "Slight": "#22a884", "Mild": "#2c738e", "Moderate": "#46307e"}
HEARING_COLORS = {"NH": "#7ac943", "HL": "#3b2c74"}     # normal hearing / hearing loss (PTA color scale ends)
REGION_COLORS = {"apical": "#009E73", "basal": "#CC79A7"}
TYPE_COLORS = {"LS": plt.get_cmap("Blues")(0.35), "MS": plt.get_cmap("Blues")(0.6), "HS": plt.get_cmap("Blues")(0.9)}
FIBER_TYPES_LOST = {"NO_CND": [], "CND_LS_MS": [0, 1], "CND_all": [0, 1, 2]}
COND_NAMES = {"NO_CND": "No CND", "CND_LS_MS": "CND (LS+MS)", "CND_all": "CND (all fibers)"}
LABELS = ["aba", "ada", "aga", "aka", "ana", "asa", "asha", "ata", "ava", "aza"]


# ------------------------------------------------------------------------------------------------ data
class _AE(nn.Module):
    def __init__(self, enc, latent, H=64, W=192):
        super().__init__()
        layers, cin = [], 1
        for c in enc:
            layers += [nn.Conv2d(cin, c, 4, 2, 1), nn.BatchNorm2d(c), nn.Sigmoid()]
            cin = c
        self.encoder = nn.Sequential(*layers)
        sh = (enc[-1], H // 2 ** len(enc), W // 2 ** len(enc))
        n = int(np.prod(sh))
        self.to_latent, self.norm = nn.Linear(n, latent), nn.BatchNorm1d(latent, affine=False)
        self.from_latent = nn.Linear(latent, n)
        dec, ch = [nn.Unflatten(1, sh)], list(enc)[::-1]
        for i in range(len(ch) - 1):
            dec += [nn.ConvTranspose2d(ch[i], ch[i + 1], 4, 2, 1), nn.BatchNorm2d(ch[i + 1]), nn.Sigmoid()]
        dec += [nn.ConvTranspose2d(ch[-1], 1, 4, 2, 1), nn.Sigmoid()]
        self.decoder = nn.Sequential(*dec)

    def encode(self, x):
        return self.norm(self.to_latent(self.encoder(x).flatten(1)))

    def decode(self, z):
        return self.decoder(self.from_latent(z))


def _first_file(cond, subject):
    return sorted(glob.glob(os.path.join(paths.RAW_NEUROGRAMS, f"50_CFs_wu_{cond}", subject, "*_neurogram_data.mat")))[0]


def load_data():
    aud = pd.read_csv(os.path.join(paths.HUMAN, "audiograms.csv")).set_index("Subject")
    subjects = sorted(os.path.basename(p) for p in glob.glob(os.path.join(paths.RAW_NEUROGRAMS, "50_CFs_wu_CND_all", "*"))
                      if os.path.basename(p) in aud.index)
    surv = []
    for s in subjects:
        m = sio.loadmat(_first_file("CND_all", s), variable_names=["age", "loss_fraction", "CFs"])
        lf, cfs = m["loss_fraction"].ravel(), m["CFs"].ravel()
        surv.append(dict(subject=s, age=float(m["age"].squeeze()), apical=100 * (1 - lf[0]), basal=100 * (1 - lf[-1])))
    surv = pd.DataFrame(surv)
    ramp = np.where(np.diff(lf) != 0)[0]
    ramp_khz = (cfs[ramp[0]] / 1000, cfs[ramp[-1] + 1] / 1000)
    healthy = sio.loadmat(_first_file(*IDEAL), variable_names=["numsponts_healthy"])["numsponts_healthy"]
    lf_age = lf / surv["age"].iloc[-1] * EXAMPLE_AGE            # loss fraction is proportional to age at every CF
    used = {}
    for c, types in FIBER_TYPES_LOST.items():
        u = healthy.copy()
        u[:, types] = np.floor(healthy[:, types] * (1 - lf_age[:, None]) + 0.5)
        used[c] = u
    path = glob.glob(os.path.join(paths.RAW_NEUROGRAMS, f"50_CFs_wu_{IDEAL[0]}", IDEAL[1], f"{TOKEN}_*_neurogram_data.mat"))[0]
    m = sio.loadmat(path)
    ng = m["neurogram_mr_LS"] + m["neurogram_mr_MS"] + m["neurogram_mr_HS"]
    t = m["t_mr"].ravel() * 1e3
    ck = torch.load(AE_CKPT, map_location="cpu", weights_only=False)
    net = _AE(ck["enc_channels"], ck["latent"]); net.load_state_dict(ck["state_dict"]); net.eval()
    xn = np.zeros((64, 192), np.float32)
    xn[:ng.shape[0], :ng.shape[1]] = np.clip(ng / ck["norm_max"], 0, 1.5)
    with torch.no_grad():
        z = net.encode(torch.tensor(xn[None, None]))
        rec = net.decode(z)[0, 0].numpy()
    # display only: cut the neurogram at the response offset (first bin after which mean activity falls below half of
    # its median during the response), removing the post-stimulus offset suppression and recovery
    act = ng.mean(0)
    ref = np.median(act[: len(act) // 2])
    below = np.flatnonzero(act < 0.5 * ref)
    n_keep = int(below[below > len(act) // 2][0]) if np.any(below > len(act) // 2) else len(act)
    fs, y = wavfile.read(glob.glob(os.path.join(paths.DATA, "stimuli", f"{TOKEN}_*.wav"))[0])
    y = y.astype(float); y = y[:, 0] if y.ndim > 1 else y
    segs = _vcv_segments(y, fs, ng, t, cfs)
    from . import ae50
    meta = ae50.load_cache("NO_CND", "MR")[1]
    pta = meta.groupby("subject").pta.first().to_dict()
    folds = {k: [u for u in v if u in pta] for k, v in ae50.outer_folds().items()}
    inner = {k: ae50.inner_split(sorted(set(pta) - set(held)), pta, 0.15, seed=k)[1] for k, held in folds.items()}
    return dict(pta=pta, folds=folds, inner=inner, aud=aud.loc[subjects], surv=surv, ramp_khz=ramp_khz, healthy=healthy, used=used, ng=ng[:, :n_keep],
                t=t[:n_keep], cfs=cfs, n_keep=n_keep, segs=segs,
                ae=dict(input=xn[:ng.shape[0], :n_keep], recon=rec[:ng.shape[0], :n_keep], z=z[0].numpy(),
                        enc=list(ck["enc_channels"]), latent=ck["latent"]),
                wav=(fs, y / np.abs(y).max()))


def _vcv_segments(y, fs, ng, t, cfs, thr_db=-15):
    """Vowel-consonant-vowel boundaries in neurogram time: speech segments are where the 20-ms RMS envelope of the token
    is within thr_db of its maximum (the masker stays below); the model's latency is the lag that best aligns that
    envelope with the neurogram's activity at 0.3-3 kHz."""
    from scipy.ndimage import uniform_filter1d
    env = np.sqrt(uniform_filter1d(y ** 2, int(0.02 * fs)))
    tw = np.arange(len(y)) / fs * 1000
    on = 20 * np.log10(env / env.max() + 1e-9) > thr_db
    edges = np.flatnonzero(np.diff(on.astype(int)))
    st, vow = (0 if on[0] else None), []
    for e in edges:
        if on[e + 1]:
            st = e + 1
        elif st is not None:
            vow.append((tw[st], tw[e])); st = None
    if st is not None:
        vow.append((tw[st], tw[-1]))
    vow = sorted([v for v in vow if v[1] - v[0] > 30], key=lambda v: v[1] - v[0])[-2:]
    vow.sort()
    act = ng[(cfs >= 300) & (cfs <= 3000)].mean(0)
    envn = np.interp(t, tw, env, right=0)
    lag = max(range(0, 80), key=lambda L: np.corrcoef(np.interp(t - L, t, envn), act)[0, 1])
    (a1, b1), (a2, b2) = vow
    return [("a", a1 + lag, b1 + lag), ("b", b1 + lag, a2 + lag), ("a", a2 + lag, b2 + lag)]


# ------------------------------------------------------------------------------------------------ drawing helpers
class Canvas:
    """Overlay axes in mm (origin top-left) for arrows, boxes and text; data axes placed in mm."""

    def __init__(self, w, h):
        self.W, self.H = w, h
        self.fig = plt.figure(figsize=(w * MM, h * MM))
        self.ov = self.fig.add_axes([0, 0, 1, 1], zorder=10)
        self.ov.set_xlim(0, w); self.ov.set_ylim(h, 0); self.ov.axis("off"); self.ov.patch.set_alpha(0)

    def axes(self, x, y, w, h, **kw):
        return self.fig.add_axes([x / self.W, 1 - (y + h) / self.H, w / self.W, h / self.H], **kw)

    def text(self, x, y, s, **kw):
        kw.setdefault("ha", "center"); kw.setdefault("va", "center"); kw.setdefault("fontsize", FS)
        kw.setdefault("zorder", 14)
        self.ov.text(x, y, s, **kw)

    def label(self, s, x, y):
        self.ov.text(x, y, s, fontsize=8, fontweight="bold", ha="left", va="top")

    def arrow(self, x1, y1, x2, y2):
        self.ov.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=6, lw=LW, color="k",
                                          shrinkA=0, shrinkB=0))

    def rect(self, x, y, w, h, fc="white", ec="k", rounded=False, lw=LW, z=11):
        p = (FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=fc, ec=ec, lw=lw, zorder=z)
             if rounded else Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z))
        self.ov.add_patch(p)

    def plus(self, x, y, r=1.1):
        self.ov.add_patch(Circle((x, y), r, fc="white", ec="k", lw=LW, zorder=12))
        self.text(x, y, "+", fontsize=FS, zorder=14)


def _neurogram(ax, img, t=None, cfs=None, ticks=True):
    ext = None if t is None else (t[0], t[-1], -0.5, img.shape[0] - 0.5)
    ax.imshow(img, origin="lower", aspect="auto", cmap="Greys",
              norm=PowerNorm(0.5, vmin=0, vmax=np.percentile(img, 99.5), clip=True), extent=ext, rasterized=True)
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(LW)
    if not ticks:
        ax.set_xticks([]); ax.set_yticks([])
    elif cfs is not None:
        tg = [0.25, 1, 4, 16]
        ax.set_yticks([int(np.argmin(np.abs(cfs / 1000 - v))) for v in tg], [f"{v:g}" for v in tg])


def _style_axes(ax):
    ax.tick_params(labelsize=FS_MIN + 0.5, width=LW, length=2, pad=1.5)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(LW)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)


def _stack(C, x, yc, n, h, w=2.0, dx=0.6, dy=0.6):
    for k in range(n):
        C.rect(x + k * dx, yc - h / 2 - k * dy + (n - 1) * dy / 2, w, h, fc=str(0.82 - 0.1 * k))
    return x + (n - 1) * dx + w


def _code(C, x, y, h, z, w=2.4):
    zn = (z - z.min()) / (np.ptp(z) + 1e-12)
    ch = h / len(z)
    for i, v in enumerate(zn):
        C.rect(x, y + i * ch, w, ch, fc=plt.get_cmap("Greys")(0.12 + 0.75 * v), ec="none", lw=0)
    C.rect(x, y, w, h, fc="none")


# ------------------------------------------------------------------------------------------------ panels
def panel_a(C, d, y0):
    C.label("a", 0, y0)
    fs, y = d["wav"]
    e = np.linspace(0, len(y), 601).astype(int)
    ax = C.axes(3, y0 + 10, 34, 16)
    ax.fill_between(e[:-1] / fs, [y[a:b].min() for a, b in zip(e[:-1], e[1:])],
                    [y[a:b].max() for a, b in zip(e[:-1], e[1:])], color="k", lw=0)
    ax.set_xlim(0, e[-2] / fs); ax.axis("off")
    C.text(20, y0 + 30, TOKEN_LABEL, style="italic")
    C.text(20, y0 + 35, "Speech token (qVCV, in noise)", fontsize=FS_MIN + 0.5)
    C.arrow(39, y0 + 18, 46, y0 + 18)
    img = plt.imread(os.path.join(paths.REPO, "assets", "ear_illustration.jpeg"))
    hh = 40 * img.shape[0] / img.shape[1]
    ax = C.axes(48, y0 + 18 - hh / 2, 40, hh); ax.imshow(img); ax.axis("off")
    C.text(68, y0 + 2.5, "Per listener: audiogram (b), age-scaled CND (c, d)", fontsize=FS_MIN + 0.5)
    C.arrow(68, y0 + 4.8, 68, y0 + 7.5)
    C.text(68, y0 + 35, "Auditory-periphery model (50 CFs)", fontsize=FS_MIN + 0.5)
    C.arrow(90, y0 + 18, 100, y0 + 18)
    ax = C.axes(111, y0 + 4, 66, 26)
    _neurogram(ax, d["ng"], d["t"], d["cfs"]); _style_axes(ax)
    ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True)
    ax.set_xticks([v for v in (0, 250, 500, 750, 1000) if v <= d["t"][-1]])
    ax.tick_params(axis="x", pad=11)                    # tick labels below the segment row
    for lab, t0, t1 in d["segs"]:                       # vowel / consonant / vowel, in neurogram time
        ax.plot([t0 + 3, t1 - 3], [-0.035, -0.035], transform=ax.get_xaxis_transform(), color="k", lw=0.8,
                clip_on=False, solid_capstyle="butt")
        ax.text((t0 + t1) / 2, -0.06, lab, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=FS,
                style="italic", clip_on=False)
    ax.set_xlabel("Time (ms)", fontsize=FS, labelpad=1); ax.set_ylabel("CF (kHz)", fontsize=FS, labelpad=1)
    ax.set_title("Mean-rate neurogram", fontsize=FS, pad=2)


def panel_b(C, d, y0):
    C.label("b", 0, y0)
    ax = C.axes(11, y0 + 3, 32, 36); _style_axes(ax)
    cols = ["0.25 kHz", "0.5 kHz", "0.75 kHz", "1.0 kHz", "1.5 kHz", "2.0 kHz", "3.0 kHz", "4.0 kHz", "6.0 kHz", "8.0 kHz"]
    f = np.array([0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8])
    # two groups: normal hearing vs hearing loss (slight, mild and moderate classes pooled)
    hl = d["aud"].Group != "Normal"
    for lab, mask, c in (("Normal hearing", ~hl, HEARING_COLORS["NH"]), ("Hearing loss", hl, HEARING_COLORS["HL"])):
        sub = d["aud"][mask][cols].astype(float).values
        for row in sub:
            ax.plot(f, row, color=c, alpha=0.2, lw=0.5)
        mu = np.nanmean(sub, 0)
        ax.plot(f, mu, color=c, lw=1.5, marker="o", ms=2, mec="white", mew=0.3, zorder=5)
        ax.text(9.4, mu[-1], f"{lab}\n(n = {len(sub)})", fontsize=FS_MIN, va="center", ha="left", clip_on=False,
                linespacing=1.1)
    ax.set_xscale("log"); ax.minorticks_off()
    ax.set_xticks([0.25, 0.5, 1, 2, 4, 8], [".25", ".5", "1", "2", "4", "8"])
    ax.set_xlim(0.22, 9); ax.set_ylim(100, -10); ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Frequency (kHz)", fontsize=FS, labelpad=1); ax.set_ylabel("Hearing threshold (dB HL)", fontsize=FS, labelpad=1)


def panel_c(C, d, y0, x0):
    C.label("c", x0, y0)
    ax = C.axes(x0 + 12, y0 + 3, 36, 36); _style_axes(ax)
    s, (lo, hi) = d["surv"], d["ramp_khz"]
    for reg, lab in (("apical", f"Apical (CF ≤ {lo:.2g} kHz)"), ("basal", f"Basal (CF ≥ {hi:.3g} kHz)")):
        fit = np.polyfit(s.age, s[reg], 1)
        ax.plot([0, 90], np.polyval(fit, [0, 90]), color=REGION_COLORS[reg], lw=1.1, zorder=2)
        ax.scatter(s.age, s[reg], s=4, color=REGION_COLORS[reg], edgecolor="white", lw=0.2, zorder=3, label=lab)
    ax.set_xlim(0, 90); ax.set_ylim(0, 105)
    ax.set_xlabel("Age (years)", fontsize=FS, labelpad=1); ax.set_ylabel("Fiber survival (%)", fontsize=FS, labelpad=1)
    ax.legend(loc="lower left", frameon=False, fontsize=FS_MIN, handletextpad=0.1, borderaxespad=0.1, markerscale=1.5)


def panel_d(C, d, y0, x0):
    # healthy cochlea (0 dB HL, no CND): numsponts_healthy of the simulation files, identical for every listener
    C.label("d", x0, y0)
    ax = C.axes(x0 + 13, y0 + 3, 44, 36); _style_axes(ax)
    cf, h = d["cfs"] / 1000, d["healthy"]
    n = h.sum(0).astype(int)
    l1, = ax.plot(cf, h[:, 0], color=TYPE_COLORS["LS"], lw=1.1)
    l2, = ax.plot(cf, h[:, 1], color=TYPE_COLORS["MS"], lw=1.1, ls=(0, (3, 2)))
    l3, = ax.plot(cf, h[:, 2], color=TYPE_COLORS["HS"], lw=1.1)
    l4, = ax.plot(cf, h.sum(1), color="k", lw=1.1)
    ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks([0.125, 0.5, 2, 8], [".125", ".5", "2", "8"])
    ax.set_xlim(cf[0], cf[-1]); ax.set_ylim(0, 1000); ax.set_yticks([0, 250, 500, 750, 1000])
    ax.set_xlabel("CF (kHz)", fontsize=FS, labelpad=1); ax.set_ylabel("Fibers per CF", fontsize=FS, labelpad=1)
    ax.set_title(f"Healthy cochlea: {int(h.sum()):,} fibers, {len(cf)} CFs", fontsize=FS, pad=2)
    lab_lsms = f"LS = MS ({n[0]:,} each)" if n[0] == n[1] else f"LS ({n[0]:,}) / MS ({n[1]:,})"
    ax.legend([(l1, l2), l3, l4], [lab_lsms, f"HS ({n[2]:,})", f"Total ({int(h.sum()):,})"],
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, loc="upper left", frameon=False, fontsize=FS_MIN,
              handlelength=1.5, handletextpad=0.3, borderaxespad=0.1, labelspacing=0.25)


def panel_e(C, d, y0):
    C.label("e", 0, y0)
    a = d["ae"]; yc = y0 + 20
    sheets = {32: 2, 64: 3, 128: 4}; hs = [15, 11, 8]
    blk = lambda chs: sum((sheets[c] - 1) * 0.6 + 2.0 for c in chs) + 1.0 * (len(chs) - 1)
    B = blk(a["enc"]); AR = 5; TW = 38                   # neurogram thumbnails widened to fill the row up to panel f
    x = 3
    ax = C.axes(x, yc - 8, TW, 16); _neurogram(ax, a["input"], ticks=False)
    C.text(x + TW / 2, yc - 11, "Neurogram", fontsize=FS)
    x += TW; C.arrow(x, yc, x + AR, yc); x += AR
    enc_x = x
    for c, hh in zip(a["enc"], hs):
        nx = _stack(C, x, yc, sheets[c], hh); C.text((x + nx) / 2, yc + 10, str(c), fontsize=FS_MIN, color="0.3"); x = nx + 1.0
    C.text(enc_x + B / 2, yc - 11, "Encoder", fontsize=FS)
    x = enc_x + B; C.arrow(x, yc, x + AR, yc); x += AR
    _code(C, x, yc - 8, 16, a["z"]); C.text(x + 1.2, yc + 10, f"z ({a['latent']})", fontsize=FS_MIN)
    zx = x + 2.4
    C.arrow(zx, yc, zx + AR, yc)
    x = zx + AR; dec_x = x
    for c, hh in zip(a["enc"][::-1], hs[::-1]):
        nx = _stack(C, x, yc, sheets[c], hh); C.text((x + nx) / 2, yc + 10, str(c), fontsize=FS_MIN, color="0.3"); x = nx + 1.0
    C.text(dec_x + B / 2, yc - 11, "Decoder", fontsize=FS)
    x = dec_x + B; C.arrow(x, yc, x + AR, yc); x += AR
    ax = C.axes(x, yc - 8, TW, 16); _neurogram(ax, a["recon"], ticks=False)
    C.text(x + TW / 2, yc - 11, "Reconstruction", fontsize=FS)
    C.text((3 + x + TW) / 2, yc + 15, "Shared autoencoder, trained on all three conditions", fontsize=FS_MIN + 0.5)
    return x + TW


def panel_f(C, d, y0, x0):
    C.label("f", x0, y0)
    top, h = y0 + 6, 30; yc = top + h / 2
    _code(C, x0 + 1, top + 7, 16, d["ae"]["z"]); C.text(x0 + 2.2, top + 4.5, "z", fontsize=FS_MIN)
    C.arrow(x0 + 3.6, yc, x0 + 15.6, yc); C.plus(x0 + 9.6, yc)
    C.text(x0 + 9.6, yc - 3.4, "σε", fontsize=FS, style="italic")
    C.text(x0 + 9.6, yc + 4.6, "Embedding\nnoise", fontsize=FS_MIN)
    C.rect(x0 + 16, yc - 7, 14, 14, rounded=True)
    C.text(x0 + 23, yc, "Classifier\n(LR, SVM,\nRF, XGB)", fontsize=FS_MIN + 0.5)
    C.arrow(x0 + 30, yc, x0 + 34, yc)
    rh = h / len(LABELS)
    for i, lab in enumerate(LABELS):
        hit = lab == TOKEN.split("_")[1]
        C.rect(x0 + 34.5, top + i * rh, 9, rh, fc="k" if hit else "white", lw=0.5)
        C.text(x0 + 39, top + (i + 0.5) * rh, f"/{lab}/", fontsize=FS_MIN, color="white" if hit else "k")
    C.text(x0 + 23, y0 + 40.5, "Same σ for every listener;\nper-listener confusion matrix", fontsize=FS_MIN + 0.5)


def panel_g(C, d, y0):
    """Listener-wise cross-validation: 94 listeners sorted by PTA; per fold, held-out / inner-validation / training."""
    C.label("g", 0, y0)
    subs = sorted(d["pta"], key=lambda u: (d["pta"][u], u))
    n = len(subs)
    x0, cw, rh, gap = 13, 98 / n, 2.3, 0.7
    top = y0 + 4
    cmap, norm = plt.get_cmap("viridis_r"), plt.Normalize(0, 55)
    for i, u in enumerate(subs):                        # PTA strip
        C.rect(x0 + i * cw, top, cw, rh, fc=cmap(norm(d["pta"][u])), ec="none", lw=0)
    C.text(x0 - 1.2, top + rh / 2, "PTA", ha="right", fontsize=FS_MIN)
    C.text(x0, top - 1.4, f"{n} listeners, sorted by PTA (low → high)", ha="left", fontsize=FS_MIN)
    for k in sorted(d["folds"]):
        yk = top + (rh + gap) * k
        held, inner = set(d["folds"][k]), set(d["inner"][k])
        for i, u in enumerate(subs):
            fc = "k" if u in held else ("0.55" if u in inner else "0.88")
            C.rect(x0 + i * cw, yk, cw, rh, fc=fc, ec="white", lw=0.15)
        C.text(x0 - 1.2, yk + rh / 2, f"Fold {k}", ha="right", fontsize=FS_MIN)
    # legend
    lx, ly = x0 + 98 + 5, top + 0.5
    items = [("k", f"Held out ({min(len(v) for v in d['folds'].values())}–{max(len(v) for v in d['folds'].values())}): "
                   "predicted, never seen in training"),
             ("0.55", "Inner validation (15%): early stopping"),
             ("0.88", "Training: autoencoder and classifiers")]
    for j, (fc, lab) in enumerate(items):
        C.rect(lx, ly + j * 3.6, 2.6, 2.3, fc=fc, ec="k" if fc == "0.88" else fc, lw=0.3)
        C.text(lx + 3.6, ly + j * 3.6 + 1.15, lab, ha="left", fontsize=FS_MIN)
    C.text(lx, ly + 3 * 3.6 + 1.4, "Each listener is predicted exactly once.\nσ: same for every listener, set so that the mean\n"
                                  "model accuracy equals the human mean (81.6%).",
           ha="left", va="top", fontsize=FS_MIN, linespacing=1.15)


def make_methods_figure(save_fn=None):
    d = load_data()
    C = Canvas(W_MM, H_MM)
    panel_a(C, d, 1)
    panel_b(C, d, 46); panel_c(C, d, 46, 66); panel_d(C, d, 46, 118)
    panel_e(C, d, 97)
    panel_f(C, d, 97, W_MM - 45)                        # right-aligned with the figure edge
    if save_fn is not None:
        save_fn(C.fig, "Fig4_methods_schematic")
    return C.fig, d
