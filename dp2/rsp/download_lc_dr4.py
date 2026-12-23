"""
DP2 light curves of the Gaia DR4 crossmatch objects that are not yet in dp2/lightcurves/
(~300k, list from dr4_lc_targets.py).

Runs on the Rubin Science Platform, in a notebook. Same table, columns and file format
as download_lc.py and download_lc_dr4_faint.py (forced photometry at every visit, time
from dp2.Visit), so the files drop straight into dp2/lightcurves/.

Before running: upload catalogs_dr4/dr4_lc_targets.csv (ids and priority only, no
labels) to the RSP home directory.
While running : every ZIP_EVERY light curves are zipped into lightcurves_dr4_<date_time>.zip
                and the csv files deleted, to keep the home directory small. Download
                and delete the zips as they appear.
After running : unzip every part into dp2/lightcurves/.

Resumable: the ids already fetched are appended to DONE_FILE, so rerunning the cell
picks up where it stopped, even after the csv files have gone into a zip. Objects the
query returns nothing for are recorded there too and written as empty files, as in
download_lc.py.
"""

import os
import shutil
import time

import pandas as pd
from lsst.rsp import get_tap_service

service = get_tap_service("tap")

TARGETS_FILE = "dr4_lc_targets.csv"
OUTPUT_DIR   = "lightcurves_dr4"
DONE_FILE    = "lightcurves_dr4_done.txt"
BATCH_SIZE   = 100        # objects per IN clause, as in download_lc.py
ZIP_EVERY    = 25_000     # light curves per zip (~90 MB of csv at the DR3 average)
MAX_BATCHES  = None       # set e.g. 50 for a first timed run
# 0-3 SOS RR/AGN/ECL/LPV, 4 other SOS classes, 5 one Gaia classifier class, 6 none or conflicting.
# 5 = everything with a class (SOS or classifier); 6 = no class, not downloaded.
MAX_PRIORITY = 5

COLUMNS = ("s.diaObjectId, s.band, s.psfFlux, s.psfFluxErr, s.visit, "
           "s.psfDiffFlux, s.psfDiffFluxErr, s.detector, "
           "s.psfFlux_flag, s.psfDiffFlux_flag, v.expMidptMJD")


def query(ids):
    job = service.submit_job(f"""
        SELECT {COLUMNS}
        FROM dp2.ForcedSourceOnDiaObject AS s
        JOIN dp2.Visit AS v ON s.visit = v.visit
        WHERE s.diaObjectId IN ({", ".join(ids)})
        ORDER BY s.diaObjectId, v.expMidptMJD
    """)
    job.run()
    job.wait(phases=["COMPLETED", "ERROR"])
    job.raise_if_error()
    df = job.fetch_result().to_table().to_pandas()
    df["diaObjectId"] = df["diaObjectId"].astype(str)
    return df


def zip_part():
    """Zip the csv files in OUTPUT_DIR into the next part and delete them."""
    files = [f for f in os.listdir(OUTPUT_DIR) if f.endswith(".csv")]
    if not files:
        return
    # named by time, not by a counter: the zips are deleted once downloaded
    name = f"lightcurves_dr4_{time.strftime('%Y%m%d_%H%M%S')}"
    shutil.make_archive(name, "zip", OUTPUT_DIR)
    for f in files:
        os.remove(os.path.join(OUTPUT_DIR, f))
    print(f"→ {name}.zip ({len(files):,} light curves)")


# targets in priority order (RR, AGN, ECL, LPV first), minus what is already done
targets = pd.read_csv(TARGETS_FILE, dtype={"diaObjectId": str})
targets = targets[targets["priority"] <= MAX_PRIORITY]
done = set(open(DONE_FILE).read().split()) if os.path.exists(DONE_FILE) else set()
todo = [i for i in targets["diaObjectId"] if i not in done]
print(f"targets {len(targets):,}, done {len(done):,}, to do {len(todo):,}")
print(targets[~targets["diaObjectId"].isin(done)]["priority"].value_counts()
      .sort_index().to_string())

os.makedirs(OUTPUT_DIR, exist_ok=True)
t0, n_ok, n_batches = time.time(), 0, 0
for start in range(0, len(todo), BATCH_SIZE):
    if MAX_BATCHES is not None and n_batches >= MAX_BATCHES:
        break
    batch = todo[start:start + BATCH_SIZE]
    n_batches += 1
    try:
        df = query(batch)
    except Exception as exc:          # a failed batch is simply retried on the next run
        print(f"  batch at {start} failed: {exc}")
        continue
    for oid, sub in df.groupby("diaObjectId"):
        sub.to_csv(os.path.join(OUTPUT_DIR, f"lc_{oid}.csv"), index=False)
    for oid in set(batch) - set(df["diaObjectId"]):
        pd.DataFrame(columns=df.columns).to_csv(
            os.path.join(OUTPUT_DIR, f"lc_{oid}.csv"), index=False)
    with open(DONE_FILE, "a") as fh:
        fh.write("\n".join(batch) + "\n")

    n_ok += len(batch)
    if len(os.listdir(OUTPUT_DIR)) >= ZIP_EVERY:
        zip_part()
    if n_batches % 10 == 0:
        rate = n_ok / (time.time() - t0)
        print(f"  {n_ok:,}/{len(todo):,}  ({rate:.1f} obj/s, "
              f"ETA {(len(todo) - n_ok) / rate / 3600:.1f} h)")

zip_part()                            # whatever is left
print(f"done this run: {n_ok:,} objects in {(time.time() - t0) / 60:.0f} min")
