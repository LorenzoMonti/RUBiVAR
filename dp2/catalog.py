"""
Ground truth for DP2, built from the two Gaia crossmatch tables.

1. Gaia SOS is authoritative: an object carrying at least one `in_vari_*` flag takes
   its class from there, resolved through config.FLAG_PRIORITY.
2. Objects whose SOS one-hot row is all-false fall back to the Gaia classifier.
3. Anything left over keeps label = NaN (`label_source = "none"`).

Output rows are ordered SOS block first, then classifier, then unlabelled; within each
block by descending r_var_significance (objects with no value sort last).
"""

import os

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold

import config as C


def load_class_definitions():
    """Parse class_definition.txt → {class_name: description}."""
    defs = {}
    with open(C.CLASS_DEF_TXT) as fh:
        for line in fh:
            if line.lstrip().startswith("#"):
                continue
            parts = line.split(None, 3)
            if len(parts) < 4:
                continue
            defs[parts[2]] = parts[3].strip().strip('"')
    return defs


def _dr4_tables():
    """
    The two DR4 tables in the DR3 layout: SOS one row per DiaObject, classifier one row
    per DiaObject with best_class_name / best_class_score.

    - DiaObjects matched to two Gaia sources (87) are dropped: whichever label they
      carry, the DP2 light curve cannot be assigned to one star.
    - Classifier: every classifier that names a class counts (Ovr, OvrCv; Multiclass
      never names one). Objects whose classifiers name different classes get none.
    - lsst_diaObjectId is the id (as in the SOS table); LSST position and
      r_var_significance come from the crossmatch input (C.DP2_OBJECTS_CSV), which holds
      every DiaObject.
    """
    sos = pd.read_csv(C.SOS_CSV, dtype={"lsst_diaObjectId": str, "gaia_source_id": str})
    sos = sos.rename(columns={"lsst_diaObjectId": "diaObjectId", "gaia_source_id": "source_id",
                              "gaia_ra": "ra_gaia", "gaia_dec": "dec_gaia"})
    two = sos["diaObjectId"].duplicated(keep=False)
    print(f"DiaObjects matched to two Gaia sources: {sos.loc[two, 'diaObjectId'].nunique()}"
          f" ({int(two.sum())} rows), dropped")
    sos = sos[~two]

    clf = pd.read_csv(C.CLF_CSV, dtype={"lsst_diaObjectId": str},
                      usecols=["lsst_diaObjectId", "classifier_best_class_name",
                               "classifier_best_class_prob"])
    dp2 = (pd.read_csv(C.DP2_OBJECTS_CSV, dtype={"diaObjectId": str},
                       usecols=["diaObjectId", "ra", "dec", "r_var_significance"])
             .set_index("diaObjectId").rename(columns={"ra": "ra_lsst", "dec": "dec_lsst"}))
    sos = sos.join(dp2, on="diaObjectId")

    named = clf.dropna(subset=["classifier_best_class_name"]).assign(
        best_class_name=lambda d: d["classifier_best_class_name"].replace(C.DR4_CLASS_ALIASES))
    per = named.groupby("lsst_diaObjectId").agg(
        n=("best_class_name", "nunique"), best_class_name=("best_class_name", "first"),
        best_class_score=("classifier_best_class_prob", "max"))
    print(f"Classifier: {len(per):,} objects with a class, "
          f"{int((per['n'] > 1).sum())} with disagreeing classifiers, dropped")
    clf = (per[per["n"] == 1].drop(columns="n").reset_index()
              .rename(columns={"lsst_diaObjectId": "diaObjectId"}))
    return sos, clf


def build(min_clf_score=None):
    """Merge SOS + classifier into the labelled catalog. Returns the DataFrame."""
    min_clf_score = C.MIN_CLF_SCORE if min_clf_score is None else min_clf_score

    print(f"Gaia {C.GAIA_RELEASE.upper()} → {C.CATALOG_DIR}")
    if C.GAIA_RELEASE == "dr3":
        sos = pd.read_csv(C.SOS_CSV, dtype={"diaObjectId": str, "source_id": str})
        clf = pd.read_csv(C.CLF_CSV, dtype={"diaObjectId": str, "source_id": str})
    else:
        sos, clf = _dr4_tables()
    print(f"SOS        : {len(sos):,} rows")
    print(f"Classifier : {len(clf):,} rows")

    flags = [f for f, _ in C.FLAG_PRIORITY]
    missing = set(flags) - set(sos.columns)
    if missing:
        raise KeyError(f"SOS table is missing expected flags: {sorted(missing)}")
    for f in flags:
        sos[f] = sos[f].astype(str).str.lower() == "true"

    # ── SOS label: first flag that fires, in priority order ───────────────────
    sos["n_sos_flags"] = sos[flags].sum(axis=1)
    label = pd.Series(pd.NA, index=sos.index, dtype="object")
    for flag, cls in C.FLAG_PRIORITY:
        label = label.mask(label.isna() & sos[flag], cls)
    sos["label"] = label

    # Traceability: keep every flag that fired, not just the winning one.
    short = {f: f.replace("in_vari_", "") for f in flags}
    flag_vals = sos[flags].to_numpy()
    sos["sos_flags"] = [
        "|".join(short[f] for f, on in zip(flags, row) if on) or pd.NA
        for row in flag_vals
    ]

    n_sos = int(sos["label"].notna().sum())
    print(f"\nLabelled by SOS       : {n_sos:,}  ({n_sos / len(sos) * 100:.1f}%)")
    print(f"  multi-flag resolved : {int((sos['n_sos_flags'] > 1).sum()):,}")

    # ── Classifier fallback ───────────────────────────────────────────────────
    cat = sos.merge(
        clf[["diaObjectId", "best_class_name", "best_class_score"]],
        on="diaObjectId", how="left",
    )

    usable_clf = cat["best_class_name"].notna()
    if min_clf_score is not None:
        usable_clf &= cat["best_class_score"] >= min_clf_score
        print(f"Classifier score cut  : >= {min_clf_score}")

    from_clf = cat["label"].isna() & usable_clf
    cat.loc[from_clf, "label"] = cat.loc[from_clf, "best_class_name"]

    cat["label_source"] = np.select(
        [cat["n_sos_flags"] > 0, from_clf], ["sos", "classifier"], default="none"
    )
    # A score is meaningful only for classifier labels; SOS membership carries none.
    cat["label_score"] = cat["best_class_score"].where(cat["label_source"] == "classifier")

    print(f"Labelled by classifier: {int(from_clf.sum()):,}")
    print(f"Unlabelled            : {int((cat['label_source'] == 'none').sum()):,}"
          + ("" if C.KEEP_UNLABELLED else ", dropped"))
    if not C.KEEP_UNLABELLED:
        cat = cat[cat["label_source"] != "none"]

    # ── Sort: SOS block, classifier block, unlabelled; then by significance ───
    cat["_order"] = cat["label_source"].map(C.SOURCE_ORDER)
    cat = cat.sort_values(
        ["_order", "r_var_significance"], ascending=[True, False], kind="mergesort"
    ).drop(columns="_order")


    cols = [
        "diaObjectId", "source_id", "label", "label_source", "label_score",
        "field", "field_fold",
        "r_var_significance", "n_sos_flags", "sos_flags",
        "ra_lsst", "dec_lsst", "ra_gaia", "dec_gaia", "phot_variable_flag",
    ]
    cat = cat[[c for c in cols if c in cat.columns]]

    C.ensure_dirs(C.CATALOG_DIR)
    cat.to_csv(C.LABELED_CSV, index=False)

    print(f"\n{'=' * 62}")
    print(f"Saved → {C.LABELED_CSV}  ({len(cat):,} rows)")
    print(f"{'=' * 62}")
    print("\nLabel × source:")
    pivot = (cat.pivot_table(index="label", columns="label_source",
                             values="diaObjectId", aggfunc="count", fill_value=0)
                .assign(total=lambda d: d.sum(axis=1))
                .sort_values("total", ascending=False))
    print(pivot.to_string())
    print(f"\nTotal labelled: {int(cat['label'].notna().sum()):,} / {len(cat):,}")

    return cat


def _visits(oid):
    path = os.path.join(C.LC_DIR, f"lc_{oid}.csv")
    if not os.path.exists(path):
        return np.zeros(0, np.int64)
    return np.unique(pd.read_csv(path, usecols=["visit"])["visit"].dropna().astype(np.int64))


def visit_fields(ids):
    """
    Field of each object: connected components of the graph linking objects to the
    visits they were observed in (see config, "Sky fields"). -1 without a light curve.
    """
    from multiprocessing import Pool, cpu_count
    with Pool(max(1, cpu_count() - 1)) as pool:
        vis = pool.map(_visits, ids, chunksize=64)
    rows = np.repeat(np.arange(len(ids)), [len(v) for v in vis])
    _, cols = np.unique(np.concatenate(vis), return_inverse=True)
    n = len(ids) + cols.max() + 1
    graph = coo_matrix((np.ones(len(rows)), (rows, cols + len(ids))), shape=(n, n))
    comp = connected_components(graph, directed=False)[1][:len(ids)]
    field = pd.factorize(comp)[0]
    field[[len(v) == 0 for v in vis]] = -1
    return field


def build_fields():
    """
    Add `field` / `field_fold` to the labelled catalog. A stage of its own because the
    fields come from the visits, i.e. from the light curves downloaded for this
    catalog's objects (rsp/download_lc.py).
    """
    cat = assign_fields(load())
    cat.to_csv(C.LABELED_CSV, index=False)
    print(f"Saved → {C.LABELED_CSV}")
    return cat


def assign_fields(cat):
    """
    Group objects into sky fields and deal whole fields into C.N_FIELD_FOLDS folds.

    Folds are balanced on trusted labels (GroupKFold); unlabelled objects inherit the
    fold of their field. Written into the catalog as `field` / `field_fold` so every
    stage holds out the same fields. Needs the light curves (for the visit ids).
    """
    field = visit_fields(cat["diaObjectId"].to_numpy())

    lab = np.where(cat["label"].notna().to_numpy()
                   & trusted(cat["label"], cat["label_source"]) & (field >= 0))[0]
    fold_of_field = {}
    for k, (_, te) in enumerate(GroupKFold(C.N_FIELD_FOLDS).split(lab, groups=field[lab])):
        fold_of_field.update({f: k for f in np.unique(field[lab[te]])})
    cat["field"] = field
    cat["field_fold"] = [fold_of_field.get(f, -1) for f in field]

    print(f"\nSky fields: {len(set(field) - {-1})} (objects sharing visits), "
          f"{C.N_FIELD_FOLDS} folds of whole fields")
    t = cat.iloc[lab]
    print(pd.crosstab(t["field_fold"], t["label"])
            .reindex(columns=target_classes(cat), fill_value=0).to_string())
    return cat


def load():
    """Read the labelled catalog built by `build()`."""
    return pd.read_csv(C.LABELED_CSV, dtype={"diaObjectId": str, "source_id": str,
                                             "sos_flags": str})


def trusted(labels, sources):
    """
    Boolean mask: is this label usable? Target-class labels must come from
    C.TARGET_SOURCES; every other label is kept whatever its source.
    """
    targets = set(target_classes())
    labels = np.asarray(labels, dtype=object)
    sources = np.asarray(sources, dtype=object)
    in_target = np.array([l in targets for l in labels])
    return ~in_target | np.isin(sources, C.TARGET_SOURCES)


def target_classes(cat=None):
    """
    Classes the multiclass head predicts: C.TARGET_CLASSES when pinned, otherwise
    every class with at least C.MIN_TARGET_SIZE labelled members.
    """
    if C.TARGET_CLASSES is not None:
        return list(C.TARGET_CLASSES)
    cat = load() if cat is None else cat
    counts = cat["label"].value_counts()
    keep = counts[counts >= C.MIN_TARGET_SIZE]
    # Target class first, then by population — keeps reports readable.
    ordered = [C.POSITIVE_CLASS] if C.POSITIVE_CLASS in keep.index else []
    ordered += [c for c in keep.index if c != C.POSITIVE_CLASS]
    return ordered
