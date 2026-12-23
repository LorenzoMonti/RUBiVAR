"""
Gaia DR4 epoch photometry (G, BP, RP) of the DR4 RR Lyrae with a DP2 counterpart and
int_average_g > G_MIN (crossmatch of dr4_rr_xmatch.py), with a plot: each band against
time and folded on the DR4 period.

The archive's DataLink server is called directly: astroquery's load_data asks for
data structures the DR4 server rejects (HTTP 500); DATAMODEL_GAIA + csv works.
Times are Gaia's: BJD(TCB) - 2455197.5.

    python dr4_gaia_epochs.py [G_MIN]
"""

import io
import os
import sys
import time

import pandas as pd
import requests

import config as C
from dr4_rr_xmatch import OUT_CSV as XMATCH_CSV

DATA_URL = "https://gea.esac.esa.int/data-server/data"
BANDS = {"g": "#5a5a5a", "bp": "#2a5caa", "rp": "#b8322a"}
GAIA_T0_BJD = 2455197.5
PLOT_MIN_SNR = 5
EPOCH_DIR = os.path.join(C.CATALOG_DIR, "gaia_dr4_epochs")   # one csv per source


def fetch(source_ids, chunk=5, tries=3):
    """Epoch photometry of source_ids, one row per transit (the archive's columns).
    Each source is cached in EPOCH_DIR as soon as it arrives, so a rerun resumes after
    the server drops the connection (it does on ~60 sources at once, and at times on
    any request)."""
    os.makedirs(EPOCH_DIR, exist_ok=True)
    path = lambda sid: os.path.join(EPOCH_DIR, f"{sid}.csv")
    todo = [sid for sid in source_ids if not os.path.exists(path(sid))]
    for i in range(0, len(todo), chunk):
        for attempt in range(tries):
            try:
                r = requests.post(DATA_URL, timeout=600, data={
                    "RETRIEVAL_TYPE": "EPOCH_PHOTOMETRY", "RELEASE": "Gaia DR4",
                    "DATA_STRUCTURE": "DATAMODEL_GAIA", "FORMAT": "csv",
                    "ID": ",".join(map(str, todo[i:i + chunk]))})
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == tries - 1:
                    raise
                time.sleep(30)
        ep = pd.read_csv(io.StringIO(r.text))
        for sid, e in ep.groupby("source_id"):
            e.to_csv(path(sid), index=False)
        print(f"  Gaia epochs: {i + len(todo[i:i + chunk])}/{len(todo)} new sources", flush=True)
    return pd.concat([pd.read_csv(path(sid)) for sid in source_ids if os.path.exists(path(sid))],
                     ignore_index=True)


def long_format(ep, x):
    """One row per (transit, band): time, flux, mag, flux_over_error, + the RR's period."""
    rows = []
    for b in BANDS:
        t = ep[["source_id", "transit_id", f"{b}_obs_time", f"{b}_flux", f"{b}_flux_error",
                f"{b}_flux_over_error", f"{b}_mag"]].copy()
        t.columns = ["source_id", "transit_id", "time", "flux", "flux_error",
                     "flux_over_error", "mag"]
        rows.append(t.assign(band=b.upper()))
    ts = pd.concat(rows).dropna(subset=["time"])
    ts["bjd_tcb"] = ts["time"] + GAIA_T0_BJD
    per = x.set_index("source_id")
    ts["gaia_period"] = ts["source_id"].map(per["pf"].fillna(per["p1_o"]))
    ts["gaia_epoch_g"] = ts["source_id"].map(per["epoch_g"])
    ts["gaia_int_average_g"] = ts["source_id"].map(per["int_average_g"])
    ts["diaObjectId"] = ts["source_id"].map(per["diaObjectId_dp2"])
    return ts.sort_values(["source_id", "band", "time"])


def plot(ts, out, colours=BANDS, survey="Gaia", min_snr=PLOT_MIN_SNR):
    """
    One row per star: each band against time and folded on the DR4 period, phase 0 at
    the DR4 epoch of maximum (epoch_g), so Gaia and DP2 plots line up. ts needs
    source_id, diaObjectId, band, time (BJD - 2455197.5), mag, flux_over_error,
    gaia_period, gaia_epoch_g, gaia_int_average_g. Epochs below min_snr are left out
    of the plot, not of the CSV.
    """
    import matplotlib.pyplot as plt
    ts = ts[ts["mag"].notna() & (ts["flux_over_error"] >= min_snr)]
    stars = ts.groupby("source_id", sort=False)
    fig, axes = plt.subplots(stars.ngroups, 2, figsize=(10, 2.6 * stars.ngroups),
                             squeeze=False, gridspec_kw={"width_ratios": [1.4, 1]})
    for (sid, s), (ax_t, ax_p) in zip(stars, axes):
        period = s["gaia_period"].iloc[0]
        for band, b in s.groupby("band", sort=False):
            colour = colours[band.lower()]
            phase = ((b["time"] - s["gaia_epoch_g"].iloc[0]) / period) % 1
            ax_t.plot(b["time"], b["mag"], ".", ms=4, color=colour)
            for shift in (0, 1):
                ax_p.plot(phase + shift, b["mag"], ".", ms=4, color=colour,
                          label=None if shift else f"{band} ({len(b)})")
        ax_t.set_title(f"Gaia DR4 {sid}  (DP2 {s['diaObjectId'].iloc[0]})  "
                       f"G = {s['gaia_int_average_g'].iloc[0]:.2f}", fontsize=9, loc="left")
        ax_p.set_title(f"{survey}, folded on P = {period:.5f} d (DR4)", fontsize=9, loc="left")
        ax_t.set_xlabel("BJD − 2455197.5")
        ax_p.set_xlabel("phase (0 = DR4 maximum)")
        for ax in (ax_t, ax_p):
            ax.invert_yaxis()
            ax.set_ylabel(f"{survey} mag")
        ax_p.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(g_min=20.5):
    g_min = float(g_min)
    x = pd.read_csv(XMATCH_CSV, usecols=["source_id", "diaObjectId_dp2", "int_average_g",
                                         "pf", "p1_o", "epoch_g"])
    x = x[x["int_average_g"] > g_min]
    ep = fetch(x["source_id"])
    ts = long_format(ep, x)

    tag = f"{g_min:g}".replace(".", "p")
    out_csv = os.path.join(C.CATALOG_DIR, f"dr4_rr_G{tag}_gaia_epochs.csv")
    out_png = os.path.join(C.RESULTS_DIR, f"dr4_rr_G{tag}_gaia_epochs.png")
    ts.to_csv(out_csv, index=False)
    plot(ts, out_png)

    print(f"DR4 RR Lyrae with a DP2 counterpart and G > {g_min:g}: {len(x)}, "
          f"{ep['source_id'].nunique()} with epoch photometry")
    print(ts[ts["mag"].notna()].groupby(["source_id", "band"]).size().unstack().to_string())
    print(f"→ {out_csv}\n→ {out_png}")


if __name__ == "__main__":
    main(*sys.argv[1:])
