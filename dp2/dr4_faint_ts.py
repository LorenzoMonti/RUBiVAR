"""
g and r time series of the faint DR4 RR Lyrae with a DP2 counterpart (int_average_g >
G_MIN), from the crossmatch of dr4_rr_xmatch.py, for combining with Gaia DR4 epochs;
plotted like dr4_gaia_epochs.py (same time axis, phase 0 at the DR4 maximum).

Light curves are the DP2 forced photometry (ForcedSourceOnDiaObject) of lightcurves/.
The objects without one are written to MISSING_CSV; rsp/download_lc_dr4_faint.py
downloads them on the RSP.

Times: expMidptMJD is taken as TAI (the Rubin convention) at Cerro Pachón and moved to
the barycentre (BJD_TDB), the frame of the Gaia epochs (BJD_TCB: TCB - TDB ~ 20 s,
negligible here).

    python dr4_faint_ts.py [G_MIN]
"""

import os
import sys

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time

import config as C
from dr4_gaia_epochs import GAIA_T0_BJD, plot
from dr4_rr_xmatch import OUT_CSV as XMATCH_CSV

BANDS = {"g": "#2a7f62", "r": "#b8322a"}
AB_ZP_NJY = 31.4   # m_AB = 31.4 - 2.5 log10(flux / nJy)
PLOT_MIN_SNR = 5   # as for Gaia
RUBIN = EarthLocation.from_geodetic(lon=-70.7494 * u.deg, lat=-30.2444 * u.deg,
                                    height=2663 * u.m)


def bjd_tdb(mjd_tai, ra, dec):
    t = Time(mjd_tai, format="mjd", scale="tai", location=RUBIN)
    return (t.tdb + t.light_travel_time(SkyCoord(ra * u.deg, dec * u.deg))).jd


def main(g_min=20.0):
    g_min = float(g_min)
    x = pd.read_csv(XMATCH_CSV, usecols=["source_id", "diaObjectId_dp2", "ra_dp2", "dec_dp2",
                                         "int_average_g", "pf", "p1_o", "epoch_g"])
    x = x[x["int_average_g"] > g_min].rename(columns={"diaObjectId_dp2": "diaObjectId"})
    path = lambda oid: os.path.join(C.LC_DIR, f"lc_{oid}.csv")
    have = x["diaObjectId"].map(lambda oid: os.path.exists(path(oid)))

    tag = f"{g_min:g}".replace(".", "p")
    missing_csv = os.path.join(C.CATALOG_DIR, f"dr4_rr_G{tag}_missing_lc.csv")
    x.loc[~have, ["diaObjectId", "source_id"]].to_csv(missing_csv, index=False)

    ts = []
    for row in x[have].to_dict("records"):   # iterrows would turn the ids into floats
        lc = pd.read_csv(path(row["diaObjectId"]))
        lc = lc[lc["band"].isin(BANDS)]
        if lc.empty:
            continue
        flux = lc["psfFlux"].where(lc["psfFlux"] > 0)
        bjd = bjd_tdb(lc["expMidptMJD"].to_numpy(), row["ra_dp2"], row["dec_dp2"])
        ts.append(pd.DataFrame({
            "source_id": row["source_id"], "diaObjectId": row["diaObjectId"],
            "gaia_int_average_g": row["int_average_g"],
            # pf for RRab/RRd, p1_o for RRc; epoch_g: DR4 maximum, BJD - 2455197.5
            "gaia_period": row["pf"] if np.isfinite(row["pf"]) else row["p1_o"],
            "gaia_epoch_g": row["epoch_g"],
            "band": lc["band"], "mjd_tai": lc["expMidptMJD"], "bjd_tdb": bjd,
            "time": bjd - GAIA_T0_BJD,
            "psfFlux_nJy": lc["psfFlux"], "psfFluxErr_nJy": lc["psfFluxErr"],
            "flux_over_error": lc["psfFlux"] / lc["psfFluxErr"],
            "mag": AB_ZP_NJY - 2.5 * np.log10(flux),
            "mag_error": 2.5 / np.log(10) * lc["psfFluxErr"] / flux,
            "psfFlux_flag": lc["psfFlux_flag"].astype(bool)}))
    ts = pd.concat(ts).sort_values(["source_id", "band", "time"])
    out_csv = os.path.join(C.CATALOG_DIR, f"dr4_rr_G{tag}_dp2_ts_gr.csv")
    out_png = os.path.join(C.RESULTS_DIR, f"dr4_rr_G{tag}_dp2_ts_gr.png")
    ts.to_csv(out_csv, index=False)
    plot(ts[~ts["psfFlux_flag"]], out_png, colours=BANDS, survey="DP2", min_snr=PLOT_MIN_SNR)

    print(f"DR4 RR Lyrae with a DP2 counterpart and G > {g_min:g}: {len(x)}")
    print(f"  with a DP2 light curve here: {ts['source_id'].nunique()} → {len(ts):,} g/r "
          f"epochs\n  without (download on the RSP): {(~have).sum()} → {missing_csv}")
    print(ts.groupby(["source_id", "band"]).size().unstack().to_string())
    print(f"→ {out_csv}\n→ {out_png}")


if __name__ == "__main__":
    main(*sys.argv[1:])
