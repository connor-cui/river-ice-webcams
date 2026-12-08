# AI-assisted (Claude), 2026-12-07, see ai_log.md
"""Missing baselines declared in docs/methods_plan.md amendment 4 (dev only, same harness).
  python methods_baselines.py -> results/methods_baselines_dev.csv (+ out-of-fold predictions in data/unlab/oof/)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import methods_base as mb  # noqa: E402
import methods_eval as me  # noqa: E402

ROOT = me.ROOT


def extra_table():
    e = pd.read_csv(me.RES / "error_analysis_predictions.csv")[["image_key", "mean_grey", "std_grey", "lap_var",
                                                                "visit_time_utc"]]
    f = pd.read_csv(ROOT / "data" / "interim" / "visit_fdd.csv")[["image_key", "afdd_net"]].drop_duplicates("image_key")
    cams = pd.read_csv(ROOT / "data" / "interim" / "cameras_cold.csv")[["camId", "lat"]]
    return e.merge(f, on="image_key", how="left"), cams.set_index("camId").lat


def bal_w(y):
    w = np.where(y == 1, 0.5 / max(y.mean(), 1e-6), 0.5 / max(1 - y.mean(), 1e-6))
    return w / w.mean()


class KNN:
    def fit(self, tr, ctx):
        X = ctx.X(tr, "cls")
        self.sc = StandardScaler().fit(X)
        y = tr.y.to_numpy()
        self.m = KNeighborsClassifier(15, weights="distance", metric="cosine").fit(self.sc.transform(X), y)
        self.prior = y.mean()
        return self

    def predict(self, rows, ctx):
        p = self.m.predict_proba(self.sc.transform(ctx.X(rows, "cls")))[:, 1]
        # class balance: reweight neighbour votes by inverse class frequency (equivalent to a prior correction)
        a, b = p / self.prior, (1 - p) / (1 - self.prior)
        return a / (a + b)


class MLP:
    def fit(self, tr, ctx):
        X = ctx.X(tr, "cls")
        self.sc = StandardScaler().fit(X)
        y = tr.y.to_numpy()
        Z = self.sc.transform(X)
        # sklearn's MLP has no sample weights: balance by oversampling the ice class to equal counts
        rng = np.random.default_rng(0)
        ice, op = np.where(y == 1)[0], np.where(y == 0)[0]
        idx = np.r_[op, rng.choice(ice, len(op), replace=True)]
        self.ms = [MLPClassifier((256,), early_stopping=True, validation_fraction=0.1, max_iter=500,
                                 random_state=s).fit(Z[idx], y[idx]) for s in range(5)]
        return self

    def predict(self, rows, ctx):
        Z = self.sc.transform(ctx.X(rows, "cls"))
        return np.mean([m.predict_proba(Z)[:, 1] for m in self.ms], 0)


class Tabular:
    def __init__(self, kind):
        self.kind = kind

    def _X(self, rows, ctx):
        t = ctx._extra.set_index("image_key").reindex(rows.image_key)
        if self.kind == "image_stats":
            X = t[["mean_grey", "std_grey", "lap_var"]].to_numpy(float)
            X[:, 2] = np.log1p(X[:, 2])
        else:
            m = rows.month.to_numpy()
            onehot = np.stack([(m == k).astype(float) for k in (11, 12, 1, 2, 3, 4)], 1)
            lat = rows.camera.map(ctx._lat).to_numpy(float)
            fdd = t.afdd_net.to_numpy(float)
            X = np.c_[onehot, lat, fdd]
        return X

    def _fill(self, X):
        X = X.copy()
        r, c = np.where(np.isnan(X))
        X[r, c] = self.med[c]                       # median of the training rows (missing weather stations)
        return X

    def fit(self, tr, ctx):
        X = self._X(tr, ctx)
        self.med = np.nanmedian(X, 0)
        X = self._fill(X)
        self.sc = StandardScaler().fit(X)
        self.m = LogisticRegression(class_weight="balanced", max_iter=2000).fit(self.sc.transform(X), tr.y)
        return self

    def predict(self, rows, ctx):
        return self.m.predict_proba(self.sc.transform(self._fill(self._X(rows, ctx))))[:, 1]


def qualifier_baseline(dev):
    q = pd.read_csv(me.U / "usgs_daily.csv")
    qd = {(s, d): v for s, d, v in zip(q.site, q.day, q.ice)}
    day = pd.to_datetime(dev.image_time_utc, utc=True).dt.strftime("%Y-%m-%d")
    v = np.array([qd.get((s, d), np.nan) for s, d in zip(dev.site, day)], float)
    ok = ~np.isnan(v)
    m = me.metrics(dev.y[ok], v[ok])
    return {"method": "B3 USGS daily qualifier on visit day (no training)", "n": int(ok.sum()),
            "coverage": float(ok.mean()), **{k: m[k] for k in ("ba", "precision", "recall", "specificity", "mcc")},
            "agreement_with_crew_label": float((v[ok] == dev.y[ok]).mean())}


def main():
    dev, _ = me.table()
    ctx = me.Ctx(unlabelled=False)
    ctx._extra, ctx._lat = extra_table()
    rows = []
    base_row, base = me.dev_report("v1", mb.V1, dev, ctx)
    rows.append(base_row)
    for name, fac in [("B1 kNN head (k=15)", KNN), ("B2 MLP head (256)", MLP),
                      ("B4 image statistics", lambda: Tabular("image_stats")),
                      ("B5 weather and calendar", lambda: Tabular("weather"))]:
        r, _ = me.dev_report(name, fac, dev, ctx, base=base)
        rows.append(r)
        print(f"{name:28s} BA {r['ba']:.4f} dBA {r['d_ba']:+.4f} [{r['d_ba_lo']:+.4f}, {r['d_ba_hi']:+.4f}] "
              f"AUROC {r['auroc']:.4f} precision {r['precision']:.3f} recall {r['recall']:.3f}", flush=True)
    q = qualifier_baseline(dev)
    rows.append(q)
    print(f"{q['method']}: n {q['n']} ({q['coverage']:.0%} of dev), BA {q['ba']:.4f}, precision {q['precision']:.3f}, "
          f"recall {q['recall']:.3f}, agreement with crew label {q['agreement_with_crew_label']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(me.RES / "methods_baselines_dev.csv", index=False)


if __name__ == "__main__":
    main()
