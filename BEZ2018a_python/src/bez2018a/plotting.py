"""Neurogram plotting (port of ``plot_neurogram.m``)."""

import numpy as np


def plot_neurogram(t, CFs, neurogram, ax=None, n_colors=20, colorbar=True, **imshow_kwargs):
    """Plot a neurogram with a log-CF axis and a discrete viridis colormap.

    Parameters
    ----------
    t : array_like
        Time (s) of each neurogram column.
    CFs : array_like
        CF (Hz) of each row.
    neurogram : 2-D array
        ``len(CFs) x len(t)``.
    ax : matplotlib Axes, optional
    n_colors : int
        Number of colormap levels (``viridis(20)`` in the MATLAB code).
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3))
    t = np.asarray(t)
    y = np.log10(np.asarray(CFs) / 1e3)
    dt = t[1] - t[0] if t.size > 1 else 1.0
    dy = y[1] - y[0] if y.size > 1 else 1.0
    extent = [t[0] - dt / 2, t[-1] + dt / 2, y[0] - dy / 2, y[-1] + dy / 2]
    kwargs = dict(aspect="auto", origin="lower", extent=extent,
                  cmap=plt.get_cmap("viridis", n_colors), interpolation="nearest")
    kwargs.update(imshow_kwargs)
    im = ax.imshow(neurogram, **kwargs)
    yticks = np.array([0.125, 0.5, 2, 8, 16])
    ax.set_yticks(np.log10(yticks))
    ax.set_yticklabels([f"{v:g}" for v in yticks])
    ax.set_ylabel("CF (kHz)", fontsize=14)
    ax.set_xlabel("Time (s)", fontsize=14)
    ax.tick_params(labelsize=14, length=6)
    if colorbar:
        cb = ax.figure.colorbar(im, ax=ax)
        cb.set_label("spikes", fontsize=14)
    return ax
