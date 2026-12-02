# AI-assisted (Claude), 2026-12-02, see ai_log.md
"""Baseline for the method round: v1 = DINOv2-S CLS + class-weighted logistic regression, C by inner grouped CV."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lr_cv  # noqa: E402


class V1:
    feat = "cls"

    def fit(self, tr, ctx):
        X = ctx.X(tr, self.feat)
        y, g = tr.y.to_numpy(), tr.group.to_numpy()
        self.C = lr_cv.choose_C(X, y, g)
        self.f = lr_cv.Features().fit(X)
        self.clf = lr_cv._fit(self.f.transform(X), y, self.C)
        return self

    def predict(self, rows, ctx):
        return self.clf.predict_proba(self.f.transform(ctx.X(rows, self.feat)))[:, 1]


class V1ClsMean(V1):
    feat = "clsmean"
