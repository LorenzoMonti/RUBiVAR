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
    Add `field` and the fold columns to the labelled catalog. A stage of its own
    because the fields come from the visits, i.e. from the light curves downloaded for
    this catalog's objects (rsp/download_lc.py).
    """
    cat = assign_fields(load(folds=False))
    cat.to_csv(C.LABELED_CSV, index=False)
    print(f"Saved → {C.LABELED_CSV}")
    return cat


def assign_fields(cat):
    """
    Group objects into sky fields and deal whole fields into C.N_FIELD_FOLDS folds,
    once per scheme in C.FOLD_SCHEMES (see config). Each scheme is written as
    `field_fold_<scheme>`, and `field_fold` holds C.FOLD_SCHEME's, so every stage holds
    out the same fields. Unlabelled objects inherit the fold of their field. Needs the
    light curves (for the visit ids).
    """
    cat = cat.drop(columns=[c for c in cat.columns if c.startswith("field_fold")])
    field = visit_fields(cat["diaObjectId"].to_numpy())
    cat["field"] = field
    labels = cat["label"].to_numpy(dtype=object)
    lab = (pd.notna(labels) & trusted(labels, cat["label_source"]) & (field >= 0))
    targets = np.isin(labels, target_classes(cat))
    print(f"\nSky fields: {len(set(field) - {-1})} (objects sharing visits), "
          f"{C.N_FIELD_FOLDS} folds of whole fields")

    for scheme in C.FOLD_SCHEMES:
        if scheme == "labels":
            fold_of_field = _group_folds(field, lab)
        elif scheme == "targets":
            fold_of_field = _group_folds(field, lab & targets)
        elif C.GAIA_RELEASE != "dr3" and os.path.exists(C.DR3_LABELED_CSV):
            fold_of_field = _dr3_folds(cat)
        else:
            continue
        cat[f"field_fold_{scheme}"] = [fold_of_field.get(f, -1) for f in field]
        _print_folds(cat[lab], f"field_fold_{scheme}", scheme)

    cat["field_fold"] = cat[f"field_fold_{C.FOLD_SCHEME}"]
    print(f"\nActive scheme (field_fold): {C.FOLD_SCHEME}")
    return cat


def _group_folds(field, mask):
    """{field: fold}: GroupKFold over the objects in `mask`, so folds balance on them."""
    rows = np.where(mask)[0]
    fold_of_field = {}
    for k, (_, te) in enumerate(GroupKFold(C.N_FIELD_FOLDS).split(rows, groups=field[rows])):
        fold_of_field.update({f: k for f in np.unique(field[rows[te]])})
    return fold_of_field


def _dr3_folds(cat):
    """
    {field: fold}: each field takes the DR3 fold of the objects it shares with the DR3
    catalog. Fields are built from visits, so a field never straddles two DR3 folds;
    if one ever does, or shares no object, it is left out (-1) and reported.
    """
    dr3 = pd.read_csv(C.DR3_LABELED_CSV, usecols=["diaObjectId", "field_fold"],
                      dtype={"diaObjectId": str})
    m = cat[["diaObjectId", "field"]].merge(dr3, on="diaObjectId")
    m = m[(m["field"] >= 0) & (m["field_fold"] >= 0)]
    per_field = m.groupby("field")["field_fold"].unique()
    clean = per_field[per_field.str.len() == 1].str[0]
    split = per_field.index[per_field.str.len() > 1].tolist()
    unseen = sorted(set(cat["field"]) - {-1} - set(per_field.index))
    if split or unseen:
        print(f"  dr3map: fields left out — in two DR3 folds {split}, not in DR3 {unseen}")
    return clean.astype(int).to_dict()


def _print_folds(t, col, scheme):
    """Trusted labels per fold: the target classes, OTHER, total and RR share."""
    cls = target_classes(t)
    tab = pd.crosstab(t[col], np.where(t["label"].isin(cls), t["label"], C.OTHER_CLASS))
    tab = tab.reindex(columns=cls + [C.OTHER_CLASS], fill_value=0)
    tab["N"] = tab.sum(axis=1)
    tab[f"{C.POSITIVE_CLASS} %"] = (100 * tab[C.POSITIVE_CLASS] / tab["N"]).round(2)
    print(f"\n[{scheme}]\n{tab.to_string()}")


def load(folds=True):
    """
    Read the labelled catalog built by `build()`, with `field_fold` set to
    C.FOLD_SCHEME's column (catalogs written before the schemes carry only
    `field_fold`, which is the `labels` scheme). folds=False reads it as stored.
    """
    cat = pd.read_csv(C.LABELED_CSV, dtype={"diaObjectId": str, "source_id": str,
                                            "sos_flags": str}, low_memory=False)
    col = f"field_fold_{C.FOLD_SCHEME}"
    if not folds:
        return cat
    if col in cat.columns:
        cat["field_fold"] = cat[col]
    elif "field_fold" in cat.columns and C.FOLD_SCHEME != "labels":
        raise KeyError(f"catalog has no `{col}` — rerun the fields stage.")
    return cat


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
