"""
Target list for rsp/download_lc_dr4.py: every DP2 DiaObject of the Gaia DR4 crossmatch
(catalogs_dr4/lsst_gaiadr4_sos.csv, all with nDiaSources >= 50) whose light curve is not
yet in lightcurves/, ordered so that an interrupted download still leaves the most
useful objects behind.

Priority: SOS-labelled RR, AGN, ECL, LPV (0-3), any other SOS class (4), no SOS flag but
one class from the Gaia classifiers (5), no class or classifiers that disagree (6).
Everything up to 5 is downloaded; which labels to trust (e.g. classifier RR/ECL/LPV/AGN)
is decided later, in the catalog stage. Within a priority by descending
r_var_significance (classifier table, Ovr rows), objects without one last.
Only Ovr and OvrCv ever give a class; OvrCv only to objects that Ovr already classifies.
Only ids and priority are written: no label, so the file can go to the RSP as it is.

    python3 dr4_lc_targets.py      → catalogs_dr4/dr4_lc_targets.csv
"""

import glob
import os

import pandas as pd

import config as C

DR4_DIR = os.path.join(C.BASE, "catalogs_dr4")
SOS_CSV = os.path.join(DR4_DIR, "lsst_gaiadr4_sos.csv")
CLF_CSV = os.path.join(DR4_DIR, "lsst_gaiadr4_classifier.csv")
OUT_CSV = os.path.join(DR4_DIR, "dr4_lc_targets.csv")

TARGET_FLAGS = ["in_vari_rrlyrae", "in_vari_agn", "in_vari_eclipsing_binary",
                "in_vari_long_period_variable"]


def main():
    sos = pd.read_csv(SOS_CSV, dtype={"lsst_diaObjectId": str})
    flags = [c for c in sos.columns
             if c.startswith("in_vari_") and c != "in_vari_classifier_result"]
    on = sos[flags + ["in_vari_classifier_result"]].astype(str).apply(
        lambda s: s.str.lower() == "true")

    clf = pd.read_csv(CLF_CSV, usecols=["lsst_diaObjectId", "classifier_name",
                                        "classifier_best_class_name", "r_var_significance"],
                      dtype={"lsst_diaObjectId": str})
    n_classes = (clf.dropna(subset=["classifier_best_class_name"])
                    .groupby("lsst_diaObjectId")["classifier_best_class_name"].nunique())
    classified = n_classes.index[n_classes == 1]    # classifiers that disagree: excluded

    prio = pd.Series(6, index=sos.index)
    prio[sos["lsst_diaObjectId"].isin(classified)] = 5
    prio[on[flags].any(axis=1)] = 4
    for p, flag in reversed(list(enumerate(TARGET_FLAGS))):   # RR wins over the others
        prio[on[flag]] = p
    sos["priority"] = prio

    rvar = (clf[clf["classifier_name"] == "Ovr"]
            .groupby("lsst_diaObjectId")["r_var_significance"].max())
    sos["r_var_significance"] = sos["lsst_diaObjectId"].map(rvar)

    # an object matched to two Gaia sources keeps its best priority
    t = (sos.sort_values(["priority", "r_var_significance"], ascending=[True, False],
                         na_position="last")
            .drop_duplicates("lsst_diaObjectId"))
    have = {os.path.basename(p)[3:-4] for p in glob.glob(os.path.join(C.LC_DIR, "lc_*.csv"))}
    t = t[~t["lsst_diaObjectId"].isin(have)]

    t[["lsst_diaObjectId", "priority"]].rename(
        columns={"lsst_diaObjectId": "diaObjectId"}).to_csv(OUT_CSV, index=False)
    print(f"{len(t):,} objects without a light curve ({len(have):,} already local)")
    print(t["priority"].value_counts().sort_index().to_string())
    print(f"→ {OUT_CSV}")


if __name__ == "__main__":
    main()
