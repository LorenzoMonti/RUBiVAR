"""
Paper figures from the saved predictions — the same files report.py reads — into
C.BENCH_DIR/<out>/, each as .pdf and .png:

  results    RR AUC-PR and balanced accuracy on held-out fields, mean ± std over seeds
  nights     the same objects cut to their first n nights (median RR epochs on the axis),
             95% field-bootstrap band
  learning   learning curve, mean ± std over seeds
  confusion  row-normalised confusion matrices of the seed-averaged probabilities
  split      RR AUC-PR under a random split and on held-out fields, the models and the
             sampling-only trees, mean ± std over seeds
  fields     the 18 sky fields on the base of the Rubin coverage maps (skyproj, cut
             Mollweide in RA/Dec) and towards the bulge, objects coloured by outer fold
  curves     what DP2 light curves look like: one RRab per field of very different
             cadence, r and g in time and folded on the Gaia DR3 period
  umap       held-out representations of fold UMAP_FOLD, by class and by sky field
             (not in the paper)

Colours follow the entity, never its rank: a model keeps its colour in every figure
whichever models are drawn.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix

import config as C
from bench import degrade, protocol, run, sequences

# validated categorical palette, fixed order (dataviz reference palette, light mode)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6",
          "#e34948"]
MODEL_COLOURS = dict(zip(("hgb", "vae", "transformer", "hgb_classic", "hgb_dmdt", "vae_hgb",
                          "mlp_dmdt"), SERIES))
SPLIT_COLOURS = {"random": "#b9b8b3", "fields": "#1c3f7a"}   # neutral vs dark: the
SPLIT_LABELS = {"random": "random split", "fields": "held-out sky fields"}   # split, not a model
LABELS = {"hgb": "ML: HGB", "vae": "Generative: VAE", "transformer": "DL: transformer",
          "hgb_classic": "HGB, classical only", "hgb_dmdt": "HGB, VAE input",
          "vae_hgb": "VAE + HGB head", "mlp_dmdt": "VAE encoder, no ELBO",
          "hgb_sampling": "HGB, sampling only"}
INK, INK_2, GRID, OTHER = "#0b0b0b", "#52514e", "#e4e3df", "#9b9a95"
# fields, largest first: the largest in neutral grey, the rest in palette slots the classes
# (slots 1-5) do not use, so that no field shares a colour with a class
FIELD_COLOURS = ["#c9c8c3", SERIES[7], SERIES[6], SERIES[5], INK, OTHER]
# outer folds, drawn only in the field map: five hues of different lightness, so that
# navy and blue stay apart without colour vision too; every field is labelled anyway
FOLD_COLOURS = ["#0b0b0b", "#c74d54", "#7b52c9", "#1baf7a", "#eda100"]   # off the blues
                                                                        # of the coverage
SKY, PLANE, NAVY, SLATE = "#f4f7fb", "#e2e7f0", "#0b1852", "#667082"   # talk template
BLUES = LinearSegmentedColormap.from_list(
    "blue", ["#ffffff", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
UMAP_FOLD = 2      # the most fields among the non-bulge folds, and the most RR
N_BOOT = 1000

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.facecolor": "white", "savefig.bbox": "tight",
    "lines.linewidth": 2, "lines.markersize": 5})


def _save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200)
    plt.close(fig)


def _scores(y, p, rr):
    return average_precision_score(y == rr, p[:, rr]), balanced_accuracy_score(y, p.argmax(1))


def _boot_ap(pos, s, fields, rng):
    """95% field-bootstrap interval of the AUC-PR of one model."""
    uf = np.unique(fields)
    idx = {f: np.where(fields == f)[0] for f in uf}
    vals = []
    for _ in range(N_BOOT):
        r = np.concatenate([idx[f] for f in rng.choice(uf, len(uf))])
        if pos[r].any():
            vals.append(average_precision_score(pos[r], s[r]))
    return np.percentile(vals, [2.5, 97.5])


def _results(names, oof, d, rows, rr, out):
    fig, axes = plt.subplots(1, 2, figsize=(7, 0.45 * len(names) + 0.8), sharey=True)
    per = {n: np.array([_scores(d.y[rows], p[rows], rr) for p, _ in o.values()])
           for n, o in oof.items()}
    ypos = np.arange(len(names))[::-1]
    for ax, j, title in zip(axes, (0, 1), ("RR AUC-PR", "Balanced accuracy (5 classes)")):
        for yp, n in zip(ypos, names):
            ax.errorbar(per[n][:, j].mean(), yp, xerr=per[n][:, j].std(), fmt="o",
                        color=MODEL_COLOURS[n], ecolor=MODEL_COLOURS[n], capsize=0)
            ax.annotate(f"{per[n][:, j].mean():.3f}", (per[n][:, j].mean(), yp),
                        textcoords="offset points", xytext=(0, 7), ha="center", color=INK_2)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ypos, [LABELS[n] for n in names])
    axes[0].set_ylim(-0.6, len(names) - 0.4)
    _save(fig, out, "results")


def _rr_epochs(d, rr, rows, n_keep=None):
    """Median number of epochs (positive-flux measurements) of the RR Lyrae among rows,
    each cut to its first n_keep nights when given."""
    c = sequences.load()
    out = []
    for r in rows[d.y[rows] == rr]:
        a, b = c["offsets"][r], c["offsets"][r + 1]
        keep = np.isfinite(c["mag"][a:b])
        if n_keep is not None:
            keep &= protocol.first_nights(protocol.night_of(c["t"][a:b]), n_keep)
        out.append(keep.sum())
    return np.median(out)


def _nights(names, mean, d, rr, out):
    _, deg_rows, deg_n = degrade.load()
    base = np.unique(deg_rows)
    levels = sorted(C.DEG_LEVELS)
    epochs = [_rr_epochs(d, rr, base, lev) for lev in levels] + [_rr_epochs(d, rr, base)]
    rng = np.random.default_rng(C.RANDOM_SEED)
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    x = np.arange(len(levels) + 1)
    for n in names:
        p, q = mean[n]
        sets = [(d.y[deg_rows[deg_n == lev]], q[deg_n == lev], d.fields[deg_rows[deg_n == lev]])
                for lev in levels] + [(d.y[base], p[base], d.fields[base])]
        ap = [average_precision_score(y == rr, s[:, rr]) for y, s, _ in sets]
        band = np.array([_boot_ap(y == rr, s[:, rr], f, rng) for y, s, f in sets])
        ax.fill_between(x, band[:, 0], band[:, 1], color=MODEL_COLOURS[n], alpha=0.15, lw=0)
        ax.plot(x, ap, "o-", color=MODEL_COLOURS[n], label=LABELS[n])
    chance = (d.y[base] == rr).mean()
    ax.axhline(chance, color=INK_2, lw=1, ls="--")
    ax.text(0, chance, " chance", va="bottom", color=INK_2)
    ax.set_xticks(x, [f"{lev}\n{e:.0f}" for lev, e in zip(levels, epochs)]
                  + [f"all\n{epochs[-1]:.0f}"])
    ax.set_xlabel(f"first n observing nights / median RR Lyrae epochs\n"
                  f"(objects with ≥ {C.DEG_MIN_NIGHTS} nights)")
    ax.set_ylabel("RR AUC-PR")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="upper left")
    _save(fig, out, "nights")


def _learning(names, d, rows, rr, out):
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
    for n in names:
        lc = run.load_lc(n, d)
        if not lc:
            continue
        f = sorted(next(iter(lc.values())))
        sc = np.array([[_scores(d.y[rows], s[k][rows], rr) for k in f] for s in lc.values()])
        for ax, j in zip(axes, (0, 1)):     # sc: seeds x fractions x (AUC-PR, bal_acc)
            ax.errorbar(np.array(f) * 100, sc[:, :, j].mean(0), yerr=sc[:, :, j].std(0),
                        fmt="o-", color=MODEL_COLOURS[n], label=LABELS[n], capsize=0)
    for ax, title in zip(axes, ("RR AUC-PR", "Balanced accuracy (5 classes)")):
        ax.set_title(title, loc="left")
        ax.set_xlabel("training rows used (%)")
        ax.set_xticks([25, 50, 100])
    axes[0].legend(frameon=False)
    _save(fig, out, "learning")


def _confusion(names, mean, d, rows, out):
    fig, axes = plt.subplots(1, len(names), figsize=(2.4 * len(names), 2.5), squeeze=False,
                             sharey=True)
    k = len(d.cls)
    for ax, n in zip(axes[0], names):
        cm = confusion_matrix(d.y[rows], mean[n][0][rows].argmax(1), labels=range(k),
                              normalize="true")
        ax.imshow(cm, cmap=BLUES, vmin=0, vmax=1)
        for i in range(k):
            for j in range(k):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if cm[i, j] > 0.55 else INK)
        ax.set_xticks(range(k), d.cls, rotation=45)
        ax.set_yticks(range(k), d.cls)
        ax.tick_params(length=0)
        ax.set_xlabel("predicted")
        ax.set_title(LABELS[n], loc="left")
        ax.grid(False)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0][0].set_ylabel("true (Gaia DR3)")
    _save(fig, out, "confusion")


def _split(names, d, rows, rr, out):
    names = [n for n in [*names, "hgb_sampling"] if run.load_split(n, d, "random")]
    if not names:
        return
    fig, ax = plt.subplots(figsize=(5.9, 0.55 * len(names) + 0.9))
    ypos, h = np.arange(len(names))[::-1], 0.38
    for j, split in enumerate(("random", "fields")):
        for yp, n in zip(ypos, names):
            ap = [average_precision_score(d.y[rows] == rr, p[rows, rr])
                  for p in run.load_split(n, d, split).values()]
            y0 = yp + (h / 2 + 0.02) * (1 - 2 * j)
            ax.barh(y0, np.mean(ap), xerr=np.std(ap), height=h, color=SPLIT_COLOURS[split],
                    ecolor=INK_2, label=SPLIT_LABELS[split] if yp == ypos[0] else None)
            ax.text(np.mean(ap) + np.std(ap) + 0.01, y0, f"{np.mean(ap):.2f}", va="center",
                    color=INK_2)
    chance = (d.y[rows] == rr).mean()
    ax.axvline(chance, color=INK_2, lw=1, ls="--")
    ax.text(chance, len(names) - 0.45, f" chance {chance:.2f}", color=INK_2, va="bottom")
    ax.set_yticks(ypos, [LABELS[n] for n in names])
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(names) - 0.1)
    ax.set_xlabel("RR AUC-PR")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="lower right")
    _save(fig, out, "split")


def _fields(d, rows, out, min_label=30, dec_min=-70.0, dec_max=35.0,
            zoom=(205, 300, -58, 0)):
    """
    Every labelled object on the sky by outer fold, on the base of the Rubin coverage
    maps (skyproj): a Mollweide map in RA/Dec cut to dec_min-dec_max and a zoom (RA min, RA
    max, Dec min, Dec max) towards the bulge, with the Galactic plane (b = 0, +-10 deg).
    Fields with >= min_label objects get a tag (id, size) edged in their fold's colour,
    in the zoom if they are inside it.
    """
    import catalog
    import skyproj
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from matplotlib.transforms import Bbox
    cat = catalog.load().set_index("diaObjectId").reindex(d.ids[rows])
    ra_o, dec_o = cat["ra_lsst"].to_numpy(), cat["dec_lsst"].to_numpy()
    fields, folds = d.fields[rows], d.folds[rows]
    tagged = sorted((f for f in np.unique(fields) if (fields == f).sum() >= min_label),
                    key=lambda f: -(fields == f).sum())
    where = {f: (np.median(ra_o[fields == f]), np.median(dec_o[fields == f])) for f in tagged}
    in_zoom = {f for f, (r, dd) in where.items()
               if zoom[0] < r < zoom[1] and zoom[2] < dd < zoom[3]}

    rc = plt.rc_context({"xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.labelsize": 8.5,
                         "axes.grid": False})
    rc.__enter__()
    fig = plt.figure(figsize=(7.4, 2.9))
    class Cut(skyproj.MollweideSkyproj):   # RA labels on the edges, not on the equator
        _equatorial_labels = property(lambda self: False)
    sky = Cut(ax=fig.add_axes([0.04, 0.13, 0.57, 0.8]), lon_0=0,
              extent=[-180, 180, dec_min, dec_max])
    bulge = skyproj.Skyproj(ax=fig.add_axes([0.66, 0.2, 0.32, 0.68]),
                            lon_0=np.mean(zoom[:2]), extent=list(zoom), n_grid_lon=4,
                            n_grid_lat=5)
    for sp in (sky, bulge):
        # a light frame: skyproj draws a black edge and graticule, the data should lead
        sp._boundary_lines[0].set(color="#9aa0aa", linewidth=0.6)
        sp.ax.gridlines.set(color="#c3c8d0", linewidth=0.4, linestyle=(0, (1, 2)))
        sp.draw_milky_way(width=0, color="#a6a6a6", linewidth=0.6)
        for b in (-10, 10):   # skyproj draws these at a fixed linewidth of 1
            g = SkyCoord(l=np.linspace(0, 360, 721) * u.deg, b=np.full(721, b) * u.deg,
                         frame="galactic").fk5
            sp.ax.plot(g.ra.deg, g.dec.deg, lw=0.5, color="#a6a6a6", ls=(0, (4, 3)))
        for k in range(C.N_FIELD_FOLDS):
            m = folds == k
            # plot, not scatter: skyproj's scatter draws nothing with matplotlib 3.8
            sp.ax.plot(ra_o[m], dec_o[m], ls="", marker="o", ms=0.9, mew=0,
                       color=FOLD_COLOURS[k], alpha=0.6, zorder=5, rasterized=True)
    bulge.ax.set_title("towards the bulge", fontsize=8, loc="left", pad=14)
    bulge.ax.set_xlabel("")
    bulge.ax.set_ylabel("")
    sky.ax.xaxis.label.set_fontsize(8.5)
    sky.ax.yaxis.label.set_fontsize(8.5)
    r0, r1, d0, d1 = zoom
    sky.draw_polygon([r0, r1, r1, r0], [d0, d0, d1, d1], edgecolor="#6a6a6a", linewidth=0.6)
    bulge.ax.plot(266.40, -28.94, marker="+", ms=6, mew=0.8, color="#3a3a3a", zorder=6)  # Sgr A*

    # tags: tried around the field, nearest first, until one overlaps nothing
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    placed = [t.get_window_extent(rend) for sp in (sky, bulge) for t in sp.ax.texts]
    # projected coordinates and the plain Axes.annotate: skyproj's own annotate takes
    # lon/lat but reports the wrong window extent, which the placement below relies on
    xy = {f: tuple(np.ravel(v)[0] for v in (bulge if f in in_zoom else sky).proj(*where[f]))
          for f in tagged}
    gc = bulge.ax.transData.transform(np.c_[bulge.proj(266.40, -28.94)])[0]   # Sgr A*
    placed.append(Bbox([gc - 6, gc + 6]))
    for f in np.unique(fields):   # every field's cloud (2-98th percentile) stays clear
        m = fields == f
        for sp in (sky, bulge):
            px = sp.ax.transData.transform(np.c_[sp.proj(ra_o[m], dec_o[m])])   # projected
            if not sp.ax.get_window_extent(rend).count_contains(px):
                continue
            px = px[np.hypot(*(px - np.median(px, axis=0)).T) < 100]   # not across the edge
            lo, hi = np.percentile(px, [2, 98], axis=0)
            placed.append(Bbox([lo - 2, hi + 2]))
    for f in tagged:
        m = fields == f
        k = int(folds[m][0])
        ax = (bulge if f in in_zoom else sky).ax
        box = ax.get_window_extent(rend)
        a = matplotlib.axes.Axes.annotate(ax, f"{int(f)} · {m.sum():,}", xy[f], xytext=(0, 0),
                        textcoords="offset points", fontsize=6.5, fontweight="bold",
                        ha="center", va="center", zorder=7,
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=FOLD_COLOURS[k],
                                  lw=1.0),
                        arrowprops=dict(arrowstyle="-", color="#7a7a7a", lw=0.5, shrinkA=0,
                                        shrinkB=3))
        for dist in (16, 24, 34, 46, 60):
            for ang in np.radians([0, 180, 30, 150, -30, -150, 60, 120, -60, -120, 90, -90]):
                c = np.cos(ang)   # the tag's near edge, not its centre, at the offset
                a.set_position((dist * c, dist * np.sin(ang)))
                a.set_ha("left" if c > 0.3 else "right" if c < -0.3 else "center")
                a.update_positions(rend)   # the text alone: the extent of an annotation
                e = matplotlib.text.Text.get_window_extent(a, rend).padded(4)   # has its leader
                if (box.x0 <= e.x0 and e.x1 <= box.x1 and box.y0 <= e.y0 and e.y1 <= box.y1
                        and not any(e.overlaps(p) for p in placed)):
                    break
            else:
                continue
            break
        placed.append(e)

    handles = [plt.Line2D([], [], ls="", marker="o", ms=6, color=FOLD_COLOURS[k])
               for k in range(C.N_FIELD_FOLDS)]
    labels = []
    for k in range(C.N_FIELD_FOLDS):
        m = folds == k
        nf = len(np.unique(fields[m]))
        labels.append(f"fold {k} ({nf} field{'s' if nf > 1 else ''}, {m.sum():,})")
    handles.append(plt.Line2D([], [], color="#a6a6a6", lw=0.6))
    handles.append(plt.Line2D([], [], color="#a6a6a6", lw=0.5, ls=(0, (4, 3))))
    labels.append("Galactic plane, b = 0")
    labels.append("b = ±10°")
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=7,
               frameon=False, fontsize=6.5, handletextpad=0.4, columnspacing=1.2)
    _save(fig, out, "fields")
    rc.__exit__(None, None, None)


def _curves(out, fields=(5, 0, 8), amp=(0.7, 1.1), min_snr=5):
    """
    One RRab per field in `fields`: a typical one (r amplitude in `amp`, number of points
    closest to the field's median), in time (days from the first visit) and folded on
    its Gaia DR3 period (phase 0 = brightest r point). Points with S/N < min_snr, and
    those more than 5 robust sigma (MAD) from their band's median, are not drawn.
    """
    import catalog
    import pandas as pd
    from lightcurves import read_lightcurve
    cat = catalog.load()
    rr = cat[cat["label"] == "RR"].astype({"source_id": str, "diaObjectId": str})
    gaia = pd.read_csv(os.path.join(C.CATALOG_DIR, "gaia_rr_periods.csv"),
                       dtype={"source_id": str})
    per = pd.read_csv(os.path.join(C.CATALOG_DIR, "periods.csv"), dtype={"diaObjectId": str})
    rr = (rr.merge(gaia[gaia["best_classification"] == "RRab"], on="source_id")
          .merge(per, on="diaObjectId"))
    bands = {"g": "#2a7f62", "r": "#b8322a"}

    fig, axes = plt.subplots(len(fields), 2, figsize=(7.2, 1.45 * len(fields) + 0.3),
                             gridspec_kw={"width_ratios": [2.2, 1]}, squeeze=False)
    for row, f in zip(axes, fields):
        s = rr[(rr["field"] == f) & rr["amplitude_r"].between(*amp)]
        o = s.iloc[(s["n_points"] - rr.loc[rr["field"] == f, "n_points"].median()).abs()
                   .argsort().iloc[0]]
        lc = read_lightcurve(os.path.join(C.LC_DIR, f"lc_{o['diaObjectId']}.csv"))
        lc = lc[(lc["psfFlux"] > 0) & (lc["psfFlux"] / lc["psfFluxErr"] >= min_snr)]
        lc = lc.assign(mag=31.4 - 2.5 * np.log10(lc["psfFlux"]),
                       err=1.0857 * lc["psfFluxErr"] / lc["psfFlux"])
        med = lc.groupby("band")["mag"].transform("median")   # display only: outliers
        mad = lc.groupby("band")["mag"].transform(lambda v: (v - v.median()).abs().median())
        lc = lc[(lc["mag"] - med).abs() <= 5 * 1.4826 * mad]
        t = lc["expMidptMJD"] - lc["expMidptMJD"].min()
        rband = lc["band"] == "r"
        t0 = lc.loc[rband, "expMidptMJD"].iloc[lc.loc[rband, "mag"].argmin()]
        phase = ((lc["expMidptMJD"] - t0) / o["pf"]) % 1
        for b, col in bands.items():
            m = lc["band"] == b
            kw = dict(ls="", marker="o", ms=2.2, mew=0, color=col, alpha=0.8, label=b)
            row[0].errorbar(t[m], lc.loc[m, "mag"], lc.loc[m, "err"], elinewidth=0.4, **kw)
            row[1].errorbar(phase[m], lc.loc[m, "mag"], lc.loc[m, "err"], elinewidth=0.4,
                            **kw)
        nights = int(o["n_nights"])
        row[0].set_title(f"field {f}: {nights} nights over {o['span_days']:.0f} d, "
                         f"{rband.sum() + (lc['band'] == 'g').sum()} g+r points",
                         loc="left", fontsize=8)
        row[1].set_title(f"folded, P = {o['pf']:.3f} d (Gaia DR3)", loc="left", fontsize=8)
        for ax in row:
            ax.invert_yaxis()
            ax.tick_params(labelsize=7)
        row[0].set_ylabel("mag", fontsize=7.5)
    axes[-1][0].set_xlabel("days from the first visit", fontsize=7.5)
    axes[-1][1].set_xlabel("phase", fontsize=7.5)
    axes[0][1].legend(fontsize=7, frameon=False, loc="lower right", markerscale=2,
                      handletextpad=0.2)
    fig.tight_layout(h_pad=0.6)
    _save(fig, out, "curves")


def _umap(names, d, out):
    import umap
    have = [n for n in names
            if "emb" in np.load(os.path.join(protocol.model_dir(n), f"oof_s0_f{UMAP_FOLD}.npz"))]
    if not have:
        return
    fig, axes = plt.subplots(len(have), 2, figsize=(7, 3.2 * len(have)), squeeze=False)
    for row, n in zip(axes, have):
        f = np.load(os.path.join(protocol.model_dir(n), f"oof_s0_f{UMAP_FOLD}.npz"))
        z = umap.UMAP(random_state=C.RANDOM_SEED).fit_transform(f["emb"])
        y, fields = d.y[f["rows"]], d.fields[f["rows"]]
        uf, size = np.unique(fields, return_counts=True)
        uf = uf[np.argsort(-size)]
        groups = [(c, y == i, SERIES[i]) for i, c in enumerate(d.cls)]
        fgroups = [(f"field {int(v)}", fields == v, FIELD_COLOURS[min(i, len(FIELD_COLOURS) - 1)])
                   for i, v in enumerate(uf)]
        for ax, gs, title in zip(row, (groups, fgroups), ("by class", "by sky field")):
            for lab, m, col in sorted(gs, key=lambda g: -g[1].sum()):   # small groups on top
                ax.scatter(z[m, 0], z[m, 1], s=3, color=col, label=lab, lw=0, alpha=0.8)
            ax.set_title(f"{LABELS[n]}, fold {UMAP_FOLD} held out — {title}", loc="left")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.legend(frameon=False, markerscale=3, fontsize=6.5, loc="best")
    _save(fig, out, "umap")


def figures(names, out="figures"):
    out = os.path.join(C.BENCH_DIR, out)
    C.ensure_dirs(out)
    d = protocol.load()
    rows = np.where(d.lab)[0]
    rr = d.cls.index(C.POSITIVE_CLASS)
    n_deg = len(degrade.load()[1])
    oof = {n: run.load_oof(n, d, n_deg) for n in names}
    mean = {n: (np.mean([p for p, _ in o.values()], 0), np.mean([q for _, q in o.values()], 0))
            for n, o in oof.items()}
    _results(names, oof, d, rows, rr, out)
    _nights(names, mean, d, rr, out)
    _learning(names, d, rows, rr, out)
    _confusion(names, mean, d, rows, out)
    _split(names, d, rows, rr, out)
    _fields(d, rows, out)
    _curves(out)
    _umap(names, d, out)
    print(f"  figures → {out}")
