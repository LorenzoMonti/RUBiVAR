"""
How many Gaia DR4 RR Lyrae have a DP2 counterpart, and over which G range?

1. fetch(): positions of every gaiadr4.vari_rrlyrae source from gaiadr4.gaia_source
   (public, Gaia archive), joined to the local DR4 RR table → DR4_POS_CSV.
2. match(): positional crossmatch, on this machine, with the DP2 DiaObjects of
   catalog_for_gaia_xmatch.csv (nDiaSources >= 50, the same input as the DR3
   crossmatch). Gaia positions are moved by their proper motion from ref_epoch to the
   median DP2 visit; nearest DiaObject within MATCH_RADIUS, one Gaia source per
   DiaObject. The chance-match rate is the same match with the Gaia positions shifted
   by SHIFT in declination.

    python dr4_rr_xmatch.py [rrlyrae_result.csv] [catalog_for_gaia_xmatch.csv]
"""

import os
import sys

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time

import config as C

ROOT = os.path.dirname(C.BASE)
DR4_CSV = os.path.join(ROOT, "rrlyrae_result.csv")
DP2_CSV = os.path.join(ROOT, "catalog_for_gaia_xmatch.csv")
VISITS_CSV = os.path.join(C.CATALOG_DIR, "dp2_visits.csv")
DR4_POS_CSV = os.path.join(C.CATALOG_DIR, "gaia_dr4_rrlyrae_pos.csv")
OUT_CSV = os.path.join(C.CATALOG_DIR, "dr4_rr_dp2_xmatch.csv")

MATCH_RADIUS = 1.0 * u.arcsec
SHIFT = 1.0 * u.arcmin
N_CHUNKS = 10
POS_COLS = ["source_id", "ra", "dec", "pmra", "pmdec", "ref_epoch", "phot_g_mean_mag"]


def fetch(path=DR4_CSV):
    """The local DR4 RR table with gaia_source positions added, cached in DR4_POS_CSV."""
    rr = pd.read_csv(path, low_memory=False)
    if not os.path.exists(DR4_POS_CSV):
        from astroquery.gaia import Gaia
        # one query for the whole table fails (HTTP 500): source_id slices instead
        # (cut at sorted ids: np.quantile goes through float64 and loses the last digits)
        ids = np.sort(rr["source_id"].to_numpy())
        edges = np.append(ids[np.linspace(0, len(ids), N_CHUNKS, endpoint=False).astype(int)],
                          ids[-1] + 1)
        out = []
        for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            job = Gaia.launch_job_async(
                "SELECT " + ", ".join(f"g.{c}" for c in POS_COLS)
                + " FROM gaiadr4.vari_rrlyrae AS r"
                  " JOIN gaiadr4.gaia_source AS g ON g.source_id = r.source_id"
                  f" WHERE r.source_id >= {lo} AND r.source_id < {hi}")
            out.append(job.get_results().to_pandas())
            print(f"  Gaia slice {i + 1}/{N_CHUNKS}: {len(out[-1]):,} sources", flush=True)
        pos = pd.concat(out)
        pos.columns = [c.lower() for c in pos.columns]
        pos.to_csv(DR4_POS_CSV, index=False)
    pos = pd.read_csv(DR4_POS_CSV)
    out = rr.merge(pos, on="source_id", how="left")
    print(f"DR4 RR Lyrae: {len(rr):,} in the local table, {len(pos):,} in the archive, "
          f"{out['ra'].notna().sum():,} with a position")
    return out


def dp2_epoch():
    return Time(np.median(pd.read_csv(VISITS_CSV, usecols=["expMidptMJD"])["expMidptMJD"]),
                format="mjd")


def gaia_coords(rr, epoch, shift=0 * u.deg):
    """Gaia positions at the DP2 epoch; no proper motion → position at ref_epoch."""
    dt = (epoch.jyear - rr["ref_epoch"].to_numpy()) * u.yr
    pmra, pmdec = (np.nan_to_num(rr[c].to_numpy()) * u.mas / u.yr for c in ("pmra", "pmdec"))
    dec = rr["dec"].to_numpy() * u.deg + pmdec * dt + shift
    ra = rr["ra"].to_numpy() * u.deg + pmra * dt / np.cos(dec)
    return SkyCoord(ra, dec)


def match(gaia, dp2):
    """(Gaia row, DP2 row, separation) pairs: nearest within MATCH_RADIUS, one per DiaObject."""
    idx, sep, _ = gaia.match_to_catalog_sky(dp2)
    ok = np.where(sep < MATCH_RADIUS)[0]
    m = pd.DataFrame({"g": ok, "d": idx[ok], "sep": sep[ok].arcsec}).sort_values("sep")
    return m.drop_duplicates("d")


def main(dr4_path=DR4_CSV, dp2_path=DP2_CSV):
    rr = fetch(dr4_path).dropna(subset=["ra"]).reset_index(drop=True)
    dp2 = pd.read_csv(dp2_path, usecols=["diaObjectId", "ra", "dec", "nDiaSources"])
    dp2_c = SkyCoord(dp2["ra"].to_numpy() * u.deg, dp2["dec"].to_numpy() * u.deg)
    epoch = dp2_epoch()

    m = match(gaia_coords(rr, epoch), dp2_c)
    n_chance = len(match(gaia_coords(rr, epoch, SHIFT), dp2_c))
    out = pd.concat([rr.iloc[m["g"]].reset_index(drop=True),
                     dp2.iloc[m["d"]].add_suffix("_dp2").reset_index(drop=True)], axis=1)
    out["sep_arcsec"] = m["sep"].to_numpy()
    out.to_csv(OUT_CSV, index=False)

    g = out["int_average_g"]
    print(f"DP2 DiaObjects (nDiaSources >= {dp2['nDiaSources'].min()}): {len(dp2):,}; "
          f"Gaia positions moved to J{epoch.jyear:.2f}")
    print(f"DR4 RR Lyrae with a DP2 DiaObject within {MATCH_RADIUS:.1f}: {len(out):,}"
          f"  (chance matches, positions shifted by {SHIFT:.0f}: {n_chance:,})")
    print(f"  separation median / 99th pct : {out['sep_arcsec'].median():.3f} / "
          f"{out['sep_arcsec'].quantile(0.99):.3f} arcsec")
    for name, col in (("int_average_g", g), ("phot_g_mean_mag", out["phot_g_mean_mag"])):
        print(f"  G range ({name:15s}): {col.min():.2f} – {col.max():.2f}   "
              f"1 / 50 / 99 pct: " + " / ".join(f"{v:.2f}" for v in col.quantile([.01, .5, .99])))
    print(f"\nSaved → {OUT_CSV}")


if __name__ == "__main__":
    main(*sys.argv[1:])
