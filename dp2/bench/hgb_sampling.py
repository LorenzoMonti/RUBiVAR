"""
Control for the held-out-field protocol: the trees of hgb.py, untuned, on features that
describe only the sampling of a light curve — numbers of points and nights, time span,
points per night, the fraction of points in the densest night, points per band and
quantiles of the time between consecutive points. They say nothing
about the star, so whatever they score above chance comes from recognising the field.
Scored on held-out fields and on a random split (run.split_test).
"""

import numpy as np

import config as C
from bench import hgb, protocol, sequences
from bench.hgb import DEFAULT, space  # noqa: F401

NAME = "hgb_sampling"
USES_VAL = False
UNTUNED = True
SPLITS = ("fields", "random")
DT_QUANTILES = [0.05, 0.25, 0.5, 0.75, 0.95]
_X = None


def features():
    """(n objects, 5 + len(C.BANDS) + len(DT_QUANTILES)), in the row order of d.x."""
    global _X
    if _X is None:
        c = sequences.load()
        rows = []
        for a, b in zip(c["offsets"][:-1], c["offsets"][1:]):
            t, band = c["t"][a:b], c["band"][a:b]
            dt = np.diff(t)
            per_night = np.unique(protocol.night_of(t), return_counts=True)[1]
            rows.append([b - a, len(per_night),
                         t.max() - t.min() if b > a else np.nan,
                         (b - a) / max(len(per_night), 1),
                         per_night.max() / (b - a) if b > a else np.nan,
                         *np.bincount(band, minlength=len(C.BANDS)),
                         *(np.quantile(dt, DT_QUANTILES) if len(dt) else
                           [np.nan] * len(DT_QUANTILES))])
        _X = np.array(rows, dtype=float)
    return _X


def train(d, tr, va, params, seed):
    model = hgb.HistGradientBoostingClassifier(**params, class_weight="balanced",
                                               random_state=seed).fit(features()[tr], d.y[tr])
    model.n_cls = len(d.cls)
    return model


def predict(model, d, rows):
    return hgb._proba(model, features()[rows])
