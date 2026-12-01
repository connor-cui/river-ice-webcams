# AI-assisted (Claude), 2026-11-30, see ai_log.md
"""Depth round, parts A-C of docs/depth_protocol.md (frozen before this script was run).

  python depth_methods.py            # runs A (calibration, conformal, LTT flag), B (label noise), C (usability gate)
  python depth_methods.py sheet      # B5 only: builds checks/noise_audit.html for a blind human check

Writes results/depth_*.csv and results/depth_summary.txt. Never refits on held-out photos except the disclosed B6
ablation, which is scored against held-out labels that have been seen before.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import beta as beta_dist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_utils as ev  # noqa: E402
import improve_lib as il  # noqa: E402
import lr_cv  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
NB = 2000
RNG = np.random.default_rng(20261130)
LINES = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def load():
    d = pd.read_csv(RES / "error_analysis_predictions.csv")
    v = pd.read_csv(RES / "photo_verdicts.csv").drop_duplicates("image_key")[["image_key", "verdict"]]
    d = d.merge(v, on="image_key", how="left")
    d["dev"] = d.set == "dev (out-of-fold)"
    return d


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def group_boot(df, stat, nb=NB):
    """stat(df_sub) -> float; resample whole gage groups."""
    groups = df.group.to_numpy()
    uniq = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in uniq}
    vals = []
    for _ in range(nb):
        pick = RNG.choice(uniq, len(uniq), replace=True)
        rows = np.concatenate([idx[g] for g in pick])
        v = stat(df.iloc[rows])
        if v is not None and np.isfinite(v):
            vals.append(v)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def ba(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    if len(set(y)) < 2:
        return np.nan
    return 0.5 * ((pred[y == 1] == 1).mean() + (pred[y == 0] == 0).mean())


def ece(y, p, bins=10):
    o = np.argsort(p)
    parts = np.array_split(o, bins)
    return float(sum(len(b) / len(p) * abs(y[b].mean() - p[b].mean()) for b in parts))


# ---------------------------------------------------------------- A
def part_a(d):
    rows = []
    dev, ho = d[d.dev].copy(), d[~d.dev].copy()
    say("\n== A1 calibration (Platt on dev OOF logit; v1) ==")
    pl = LogisticRegression(C=1e6).fit(logit(dev.p_v1.to_numpy())[:, None], dev.y)
    ho["p_cal"] = pl.predict_proba(logit(ho.p_v1.to_numpy())[:, None])[:, 1]
    a, b_ = pl.coef_[0][0], pl.intercept_[0]
    say(f"Platt slope {a:.3f}, intercept {b_:.3f} (slope > 1: raw scores slightly underconfident; negative intercept: the class-weighted probe is centred on a 50% prior, the dev ice share is 21%)")
    for name, col in [("raw", "p_v1"), ("Platt", "p_cal")]:
        y, p = ho.y.to_numpy(), ho[col].to_numpy()
        rows.append({"part": "A1", "what": f"held-out {name}", "brier": np.mean((p - y) ** 2),
                     "logloss": -np.mean(y * np.log(np.clip(p, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1))),
                     "ece10": ece(y, p), "ba": ba(y, p >= .5)})
        say(f"  {name}: Brier {rows[-1]['brier']:.4f}, log loss {rows[-1]['logloss']:.4f}, "
            f"ECE {rows[-1]['ece10']:.4f}, BA {rows[-1]['ba']:.4f}")
    diff = lambda s: np.mean((s.p_cal - s.y) ** 2) - np.mean((s.p_v1 - s.y) ** 2)  # noqa: E731
    lo, hi = group_boot(ho, diff)
    say(f"  Brier after - before {diff(ho):+.4f} [{lo:+.4f}, {hi:+.4f}] -> "
        f"{'calibration helps' if hi < 0 else 'no clear help'}")
    rows.append({"part": "A1", "what": "Brier diff Platt-raw", "value": diff(ho), "lo": lo, "hi": hi})

    say("\n== A2 class-conditional conformal (calibrated on dev OOF; v1) ==")
    for alpha in (0.05, 0.10):
        q = {}
        for c in (0, 1):
            s = 1 - np.where(c == 1, dev.p_v1, 1 - dev.p_v1)[dev.y.to_numpy() == c]
            n = len(s)
            q[c] = np.sort(s)[min(n - 1, int(np.ceil((n + 1) * (1 - alpha))) - 1)]
        inc1 = (1 - ho.p_v1) <= q[1]
        inc0 = ho.p_v1 <= q[0]
        cov = lambda s, c: float(((1 - s.p_v1) <= q[1])[s.y == 1].mean() if c == 1 else (s.p_v1 <= q[0])[s.y == 0].mean())  # noqa: E731
        for c, nm in ((1, "ice"), (0, "open")):
            v = cov(ho, c)
            lo, hi = group_boot(ho, lambda s, c=c: cov(s, c))
            ok = v >= 1 - alpha - 0.03
            rows.append({"part": "A2", "what": f"alpha {alpha} coverage {nm}", "value": v, "lo": lo, "hi": hi, "pass": ok})
            say(f"  α={alpha}: {nm} coverage {v:.3f} [{lo:.3f}, {hi:.3f}] target ≥ {1 - alpha - 0.03:.2f} -> {ok}")
        single = (inc1 ^ inc0).mean()
        both = (inc1 & inc0).mean()
        empty = (~inc1 & ~inc0).mean()
        say(f"  α={alpha}: singleton {single:.3f}, both labels {both:.3f}, empty {empty:.3f}")
        rows.append({"part": "A2", "what": f"alpha {alpha} set sizes", "singleton": single, "both": both, "empty": empty})

    say("\n== A3 Learn-then-Test review threshold (dev OOF; v1; target selective error ≤ 5%, δ = 0.1) ==")
    m_dev = np.abs(dev.p_v1.to_numpy() - .5)
    err_dev = ((dev.p_v1 >= .5).astype(int) != dev.y).to_numpy()
    grid = np.round(np.arange(0.49, -0.0001, -0.0025), 4)  # strict (abstain a lot) -> loose
    chosen = None
    for t in grid:
        acc = m_dev >= t
        n, k = acc.sum(), err_dev[acc].sum()
        if n == 0:
            continue
        ub = beta_dist.ppf(0.9, k + 1, n - k) if k < n else 1.0
        if ub <= 0.05:
            chosen = t
        else:
            break
    acc = m_dev >= chosen
    say(f"  frozen threshold |p-0.5| ≥ {chosen}: dev coverage {acc.mean():.3f}, dev selective error "
        f"{err_dev[acc].mean():.4f}")
    G = dev.group.nunique()
    say(f"  gage-level Hoeffding half-width at δ=0.1 with {G} groups: {np.sqrt(np.log(10) / (2 * G)):.3f} "
        "(why the bound is stated for independent photos)")
    ho["err"] = ((ho.p_v1 >= .5).astype(int) != ho.y).astype(int)
    ho["acc"] = np.abs(ho.p_v1 - .5) >= chosen
    for nm, s in [("held-out pooled", ho), ("locked test", ho[ho.set == "locked test"]),
                  ("winter 2022-23", ho[ho.set == "winter 2022-23"])]:
        se = s.err[s.acc].mean()
        lo, hi = group_boot(s, lambda z: z.err[z.acc].mean() if z.acc.any() else np.nan)
        say(f"  {nm}: coverage {s.acc.mean():.3f}, selective error {se:.4f} [{lo:.4f}, {hi:.4f}] "
            f"(all-photo error {s.err.mean():.4f}); flagged {int((~s.acc).sum())} photos hold "
            f"{int(s.err[~s.acc].sum())} of {int(s.err.sum())} errors -> {'transfers' if se <= .05 else 'does not'}")
        rows.append({"part": "A3", "what": nm, "threshold": chosen, "coverage": s.acc.mean(), "sel_err": se,
                     "lo": lo, "hi": hi, "flagged": int((~s.acc).sum()), "errors_caught": int(s.err[~s.acc].sum()),
                     "errors": int(s.err.sum()), "pass": se <= .05})

    def aurc_augrc(p, y):
        conf = np.abs(p - .5)
        o = np.argsort(-conf)
        e = ((p >= .5).astype(int) != y)[o]
        k = np.arange(1, len(e) + 1)
        return float(np.mean(np.cumsum(e) / k)), float(np.mean(np.cumsum(e) / len(e)))
    for nm, col in [("v1 raw", "p_v1"), ("v1 Platt", "p_cal")]:
        r1, r2 = aurc_augrc(ho[col].to_numpy(), ho.y.to_numpy())
        say(f"  held-out {nm}: AURC {r1:.4f}, AUGRC {r2:.4f}")
        rows.append({"part": "A3", "what": f"AURC/AUGRC {nm}", "aurc": r1, "augrc": r2})

    say("\n== A4 what the flag catches (held-out, AI verdicts) ==")
    fl = ho[(~ho.acc) & (ho.err == 1)]
    def kind(r):
        if r.verdict in ("U",):
            return "unusable"
        if r.verdict == "P":
            return "partial"
        if (r.verdict == "I" and r.y == 1) or (r.verdict == "O" and r.y == 0):
            return "photo agrees with label (model error)"
        return "photo contradicts label"
    for nm, s in [("flagged errors", fl), ("unflagged errors", ho[ho.acc & (ho.err == 1)])]:
        c = s.apply(kind, axis=1).value_counts().to_dict() if len(s) else {}
        say(f"  {nm}: {c}")
        rows.append({"part": "A4", "what": nm, "detail": json.dumps(c)})
    return rows, chosen


# ---------------------------------------------------------------- B
def rates(s):
    u = s[s.verdict.isin(["I", "O"])]
    li, lo_ = u[u.y == 1], u[u.y == 0]
    return (li.verdict == "O").mean(), (lo_.verdict == "I").mean(), len(li), len(lo_)


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def confident_learning(y, p):
    t1, t0 = p[y == 1].mean(), (1 - p)[y == 0].mean()
    conf_open = (1 - p) >= t0
    conf_ice = p >= t1
    # binary: a photo is "confidently the other class" if above that class's threshold and not above its own
    a = float((conf_open & ~conf_ice)[y == 1].mean())
    b = float((conf_ice & ~conf_open)[y == 0].mean())
    flag = ((y == 1) & conf_open & ~conf_ice) | ((y == 0) & conf_ice & ~conf_open)
    return a, b, t1, t0, flag


def part_b(d):
    rows = []
    dev, ho = d[d.dev], d[~d.dev]
    say("\n== B1 noise rates from AI verdicts (held-out, usable photos) ==")
    a, b, nli, nlo = rates(ho)
    for nm, r, n in (("alpha = P(photo open | label ice)", a, nli), ("beta = P(photo ice | label open)", b, nlo)):
        w = wilson(round(r * n), n)
        lo, hi = group_boot(ho, lambda s, nm=nm: rates(s)[0 if nm.startswith("alpha") else 1])
        say(f"  {nm}: {r:.3f} ({round(r * n)}/{n}); Wilson [{w[0]:.3f}, {w[1]:.3f}]; gage bootstrap [{lo:.3f}, {hi:.3f}]")
        rows.append({"part": "B1", "what": nm, "value": r, "n": n, "lo": lo, "hi": hi})

    say("\n== B2 confident learning on dev OOF (no verdicts used) ==")
    ca, cb, t1, t0, flag = confident_learning(dev.y.to_numpy(), dev.p_v1.to_numpy())
    say(f"  estimated alpha {ca:.3f}, beta {cb:.3f} (thresholds ice {t1:.3f}, open {t0:.3f}); flagged {int(flag.sum())} dev photos")
    dv = dev.assign(flag=flag)
    chk = dv[dv.verdict.notna()]
    if len(chk):
        contra = ((chk.verdict == "O") & (chk.y == 1)) | ((chk.verdict == "I") & (chk.y == 0))
        say(f"  among {len(chk)} dev photos with a verdict: flagged {int(chk.flag.sum())}, of which "
            f"{int((chk.flag & contra).sum())} contradict the label; unflagged contradicting {int((~chk.flag & contra).sum())}")
    ca_h, cb_h, *_ = confident_learning(ho.y.to_numpy(), ho.p_v1.to_numpy())
    say(f"  same estimator on held-out: alpha {ca_h:.3f}, beta {cb_h:.3f} vs verdicts {a:.3f}, {b:.3f}")
    rows += [{"part": "B2", "what": "CL dev", "alpha": ca, "beta": cb, "flagged": int(flag.sum())},
             {"part": "B2", "what": "CL held-out", "alpha": ca_h, "beta": cb_h}]

    say("\n== B3 season-dependent noise (held-out ice-labelled usable photos) ==")
    u = ho[(ho.y == 1) & ho.verdict.isin(["I", "O"])].assign(wrong=lambda z: (z.verdict == "O").astype(int),
                                                             brk=lambda z: z.month.isin([3, 4]))
    r_b, r_w = u.wrong[u.brk].mean(), u.wrong[~u.brk].mean()
    diffr = lambda s: s.wrong[s.brk].mean() - s.wrong[~s.brk].mean()  # noqa: E731
    lo, hi = group_boot(u, diffr)
    say(f"  Mar-Apr {r_b:.3f} ({int(u.wrong[u.brk].sum())}/{int(u.brk.sum())}) vs Nov-Feb {r_w:.3f} "
        f"({int(u.wrong[~u.brk].sum())}/{int((~u.brk).sum())}); difference {r_b - r_w:+.3f} [{lo:+.3f}, {hi:+.3f}] -> "
        f"{'breakup effect' if lo > 0 else 'not shown'}")
    rows.append({"part": "B3", "what": "wrong-rate Mar-Apr minus Nov-Feb", "value": r_b - r_w, "lo": lo, "hi": hi,
                 "pass": lo > 0})
    by_m = u.groupby("month").wrong.agg(["sum", "count"]).reset_index()
    say("  by month: " + ", ".join(f"{int(r.month)}: {int(r['sum'])}/{int(r['count'])}" for _, r in by_m.iterrows()))
    # also dev photos with verdicts (biased toward errors; descriptive only)

    say("\n== B4 noise-corrected BA (held-out, v1) ==")
    us = ho[ho.verdict.isin(["I", "O"])]
    # Menon et al. 2015 (mutually contaminated distributions): BER_noisy = (1 - a - b) BER_clean + (a + b) / 2 with
    # a = P(true open | label ice), b = P(true ice | label open), i.e. B1's alpha and beta directly.
    # (Fixed 2026-12-01 after the audit: the first version converted them to P(label | true class).)
    ba_noisy = ba(ho.y, ho.p_v1 >= .5)
    ber_clean = ((1 - ba_noisy) - (a + b) / 2) / (1 - a - b)
    rho_p, rho_m = a, b
    ba_verdict = ba((us.verdict == "I").astype(int), us.p_v1 >= .5)
    ba_label_us = ba(us.y, us.p_v1 >= .5)
    say(f"  backward noise rates used: a {rho_p:.3f}, b {rho_m:.3f}" + ("  (corrected BA outside [0, 1]: assumption fails, not reported)" if not 0 <= 1 - ber_clean <= 1 else ""))
    say(f"  BA vs USGS label (all held-out) {ba_noisy:.4f}; Menon-corrected clean BA {1 - ber_clean:.4f}")
    say(f"  clear photos only (verdict I/O, n={len(us)}): BA vs USGS label {ba_label_us:.4f}, vs photo verdict {ba_verdict:.4f}")
    rows.append({"part": "B4", "what": "BA noisy / Menon / clear-label / clear-verdict", "ba_noisy": ba_noisy,
                 "ba_menon": 1 - ber_clean, "ba_clear_label": ba_label_us, "ba_clear_verdict": ba_verdict})
    return rows, (ca, cb)


def part_b6(d, cl_rates):
    """Noise-robust training ablation on DINOv2-S CLS (improve embeddings), refit on all dev."""
    say("\n== B6 noise-robust training (ablation; held-out labels reused, disclosed) ==")
    dev, ho = d[d.dev].reset_index(drop=True), d[~d.dev].reset_index(drop=True)
    f = ROOT / "data" / "improve" / "emb_vits14_cls.npz"
    Xd = il.load_emb(f, dev.image_key).astype(np.float64)
    Xh = il.load_emb(f, ho.image_key).astype(np.float64)
    yd = dev.y.to_numpy()
    C = lr_cv.choose_C(Xd, yd, dev.group.to_numpy())
    sc = StandardScaler().fit(Xd)
    Zd, Zh = sc.transform(Xd), sc.transform(Xh)
    base = lr_cv._fit(Zd, yd, C)
    out = {"base": base.predict_proba(Zh)[:, 1]}
    # forward correction: P(noisy ice | x) = (1 - rho+) s + rho- (1 - s), class-weighted, same L2 (1/C)
    a, b = cl_rates
    n1, n0 = yd.sum(), len(yd) - yd.sum()
    ti, to = n1 * (1 - a) + n0 * b, n1 * a + n0 * (1 - b)
    rp, rm = n0 * b / ti, n1 * a / to
    w = np.where(yd == 1, len(yd) / (2 * n1), len(yd) / (2 * n0))

    def loss(theta):
        z = Zd @ theta[:-1] + theta[-1]
        s = 1 / (1 + np.exp(-z))
        q = np.clip((1 - rp) * s + rm * (1 - s), 1e-9, 1 - 1e-9)
        ll = -(w * (yd * np.log(q) + (1 - yd) * np.log(1 - q))).sum()
        g_q = -w * (yd / q - (1 - yd) / (1 - q))
        g_z = g_q * (1 - rp - rm) * s * (1 - s)
        reg = 0.5 / C * (theta[:-1] ** 2).sum()
        grad = np.append(Zd.T @ g_z + theta[:-1] / C, g_z.sum())
        return ll + reg, grad
    th0 = np.append(base.coef_[0], base.intercept_[0])
    th = minimize(loss, th0, jac=True, method="L-BFGS-B", options={"maxiter": 5000}).x
    out["forward"] = 1 / (1 + np.exp(-(Zh @ th[:-1] + th[-1])))
    # confident-learning pruning: drop dev photos CL flags (computed from dev OOF only), refit
    *_, flag = confident_learning(yd, dev.p_v1.to_numpy())
    keep = ~flag
    sc2 = StandardScaler().fit(Xd[keep])
    pr = lr_cv._fit(sc2.transform(Xd[keep]), yd[keep], C)
    out["pruned"] = pr.predict_proba(sc2.transform(Xh))[:, 1]
    say(f"  C={C}; forward rates rho+ {rp:.3f} rho- {rm:.3f} (from dev confident learning); pruned {int(flag.sum())} dev photos")
    rows = []
    us = ho.verdict.isin(["I", "O"]).to_numpy()
    for nm in ("base", "forward", "pruned"):
        pred = (out[nm] >= .5).astype(int)
        h = ho.assign(A=pred, B=(out["base"] >= .5).astype(int))
        r = {"part": "B6", "what": nm, "ba_label": ba(h.y, h.A)}
        hv = h[us].assign(y=lambda z: (z.verdict == "I").astype(int))
        r["ba_verdict"] = ba(hv.y, hv.A)
        if nm != "base":
            o, lo, hi = ev.paired_site_bootstrap_diff(hv, "A", "B", n_boot=NB, seed=3)
            r.update(diff_verdict=o, lo=lo, hi=hi, adopt=lo > 0)
            o2, lo2, hi2 = ev.paired_site_bootstrap_diff(h, "A", "B", n_boot=NB, seed=3)
            r.update(diff_label=o2, lo_label=lo2, hi_label=hi2)
            say(f"  {nm}: BA vs label {r['ba_label']:.4f} ({o2:+.4f} [{lo2:+.4f}, {hi2:+.4f}]); vs verdict "
                f"{r['ba_verdict']:.4f} ({o:+.4f} [{lo:+.4f}, {hi:+.4f}]) -> {'adopt' if lo > 0 else 'ablation only'}")
        else:
            say(f"  base refit: BA vs label {r['ba_label']:.4f}; vs verdict {r['ba_verdict']:.4f}")
        rows.append(r)
    return rows


# ---------------------------------------------------------------- C
def part_c(d):
    say("\n== C usability gate (held-out pool, grouped 5-fold CV) ==")
    ho = d[~d.dev & d.verdict.notna()].reset_index(drop=True)
    yu = (ho.verdict == "U").astype(int).to_numpy()
    X = il.load_emb(ROOT / "data" / "improve" / "emb_vitb14_clsmean.npz", ho.image_key).astype(np.float64)
    S = ho[["mean_grey", "std_grey", "lap_var", "local_hour"]].to_numpy(dtype=float)
    S = np.column_stack([S, (S[:, 3] - 12) ** 2])
    p_e, p_s = np.zeros(len(ho)), np.zeros(len(ho))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, yu, ho.group):
        for M, p in ((X, p_e), (S, p_s)):
            sc = StandardScaler().fit(M[tr])
            m = LogisticRegression(C=0.05 if M is X else 1.0, class_weight="balanced", max_iter=5000).fit(sc.transform(M[tr]), yu[tr])
            p[te] = m.predict_proba(sc.transform(M[te]))[:, 1]
    h = ho.assign(yu=yu, pe=p_e, ps=p_s)
    au = lambda s, c: roc_auc_score(s.yu, s[c]) if s.yu.nunique() == 2 else np.nan  # noqa: E731
    ae, as_ = au(h, "pe"), au(h, "ps")
    lo, hi = group_boot(h, lambda s: au(s, "pe"))
    dlo, dhi = group_boot(h, lambda s: au(s, "pe") - au(s, "ps"))
    ok = lo > .75 and dlo > 0
    say(f"  {int(yu.sum())} unusable of {len(yu)}. AUROC embedding gate {ae:.3f} [{lo:.3f}, {hi:.3f}]; "
        f"simple image stats {as_:.3f}; difference {ae - as_:+.3f} [{dlo:+.3f}, {dhi:+.3f}] -> {'gate works' if ok else 'not shown'}")
    cut = np.quantile(p_e, 0.9)
    keep = p_e < cut
    b_all, b_keep = ba(h.y, h.p_v1 >= .5), ba(h.y[keep], h.p_v1[keep] >= .5)
    caught = int(yu[~keep].sum())
    say(f"  dropping the 10% most-likely-unusable: {caught} of the {int((~keep).sum())} dropped are unusable; "
        f"v1 BA vs label {b_all:.4f} -> {b_keep:.4f}")
    return [{"part": "C", "what": "usability gate", "auroc": ae, "lo": lo, "hi": hi, "auroc_simple": as_,
             "diff": ae - as_, "dlo": dlo, "dhi": dhi, "pass": ok, "ba_all": b_all, "ba_after_gate": b_keep}]


# ---------------------------------------------------------------- B5 sheet
def sheet(d, n_disc=40, n_conc=30, seed=11):
    rng = np.random.default_rng(seed)
    d = d.assign(pred=(d.p_v1 >= .5).astype(int),
                 season=np.select([d.month.isin([11, 12]), d.month.isin([1, 2])], ["NovDec", "JanFeb"], "MarApr"))
    pick = []
    for (yv, pv, s), g in d.groupby(["y", "pred", "season"]):
        k = n_disc if yv != pv else n_conc
        pick.append(g.iloc[rng.permutation(len(g))[:k]].assign(stratum=f"y{yv}_p{pv}_{s}", stratum_n=len(g)))
    s = pd.concat(pick).sample(frac=1, random_state=seed).reset_index(drop=True)
    s["tile"] = np.arange(1, len(s) + 1)
    out = ROOT / "checks"
    out.mkdir(exist_ok=True)
    s[["tile", "image_key", "set", "stratum", "stratum_n", "y", "p_v1", "verdict"]].to_csv(out / "noise_audit_key.csv", index=False)

    def src(k):
        for base in ("data/processed/images_crop100", "data/external_2022_23/crops"):
            if (ROOT / base / k).exists():
                return "../" + base + "/" + k
        return ""
    cards = "\n".join(
        f'<figure data-t="{r.tile}"><img loading="lazy" src="{src(r.image_key)}"><figcaption>#{r.tile} '
        + "".join(f'<label><input type="radio" name="t{r.tile}" value="{v}">{v}</label>' for v in "IOPU")
        + "</figcaption></figure>" for r in s.itertuples())
    html = f"""<!doctype html><meta charset="utf-8"><title>Noise audit ({len(s)} photos)</title>
<style>body{{font:14px system-ui;margin:16px;background:#111;color:#eee}}main{{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:12px}}
figure{{margin:0;background:#1c1c1c;padding:6px;border-radius:8px}}img{{width:100%;display:block;border-radius:4px}}label{{margin-right:10px}}
button{{position:sticky;top:8px;padding:8px 14px;font-size:15px}}</style>
<h1>Blind noise audit, {len(s)} photos</h1>
<p>For each photo, judge only what you can see on the river surface: <b>I</b> = ice covers the channel, <b>O</b> = open water,
<b>P</b> = partial or shore ice, <b>U</b> = can't tell (dark, fog, snow on lens, river out of view). No labels or model scores are shown.
Answers are kept in this browser until you press Save; save as <code>checks/noise_audit_connor.csv</code>.</p>
<button onclick="save()">Save answers (<span id=n>0</span>/{len(s)})</button><main>{cards}</main>
<script>
const K='noise_audit_v1',st=JSON.parse(localStorage.getItem(K)||'{{}}');
document.querySelectorAll('input').forEach(i=>{{const t=i.name.slice(1);if(st[t]===i.value)i.checked=true;
 i.onchange=()=>{{st[t]=i.value;localStorage.setItem(K,JSON.stringify(st));cnt()}}}});
function cnt(){{document.getElementById('n').textContent=Object.keys(st).length}}cnt();
function save(){{const rows=['tile,verdict,checked_by',...Object.entries(st).map(([t,v])=>t+','+v+',Connor')].join('\\n');
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([rows],{{type:'text/csv'}}));a.download='noise_audit_connor.csv';a.click()}}
</script>"""
    (out / "noise_audit.html").write_text(html, encoding="utf-8")
    print(f"wrote checks/noise_audit.html ({len(s)} photos in {s.stratum.nunique()} strata) and checks/noise_audit_key.csv")


def main():
    d = load()
    if sys.argv[1:] == ["sheet"]:
        sheet(d)
        return
    rows = []
    ra, _ = part_a(d)
    rb, cl = part_b(d)
    rows += ra + rb + part_b6(d, cl) + part_c(d)
    pd.DataFrame(rows).to_csv(RES / "depth_results.csv", index=False)
    (RES / "depth_summary.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
    print("\nwrote results/depth_results.csv, results/depth_summary.txt")


if __name__ == "__main__":
    main()
