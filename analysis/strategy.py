"""Parte 2: del poder predictivo a una estrategia (True Backtest simplificado, ver registro E3-E5)."""
import sys, warnings; warnings.filterwarnings("ignore")
sys.argv = ["x", sys.argv[1], sys.argv[2]]
src = open(__file__.replace("strategy.py", "run_tests.py")).read().split("# ---------- objetivos ----------")[0]
exec(src)
import numpy as np, pandas as pd
from scipy.optimize import minimize
li = np.log(mi_usd)
X["MOM:ret12_1"] = li.shift(1) - li.shift(12); X["MOM:ret12"] = li - li.shift(12)
X["VALP:neg_ret36"] = -(li - li.shift(36)); X["VALP:neg_ret60"] = -(li - li.shift(60))
X["CANJE:avg3_z"] = zexp(X["CANJE:avg3"])
rules = [k for k in X if (k.startswith("TCR") and "lag1" not in k) ] 
rules = [k for k in rules] + ["CANJE:z_exp", "CANJE:avg3_z", "MOM:ret12_1", "MOM:ret12", "VALP:neg_ret36", "VALP:neg_ret60"]
# estandarizacion expandida (solo pasado). z_exp ya lo esta; dev/momentum/value: dividir por desvio expandido y centrar
def stdz(s): return zexp(s, 24) if not (":z_exp" in s.name or s.name.endswith("_z")) else s
F = {}
for r in rules:
    s = X[r].copy(); s.name = r
    z = s if (r.endswith("z_exp") or r.endswith("_z")) else zexp(s, 24)
    F[r] = (z.clip(-2, 2) / 2)
F = pd.DataFrame(F).reindex(mi_usd.index)
ret = mi_usd.pct_change()                                             # retorno mensual USD
vol12 = (r_usd.groupby(r_usd.index.to_period("M")).apply(lambda x: x.std() * np.sqrt(252)))
vol12.index = vol12.index.to_timestamp("M"); vol12 = vol12.rolling(12).apply(lambda x: np.sqrt((x**2).mean()))
scale = (0.15 / vol12.reindex(mi_usd.index)).clip(upper=2.0)
rnext = ret.shift(-1)
def exposures(f): return f * scale                                    # exposicion nocional
def pnl_gross(f): return exposures(f) * rnext
def turn_cost(f, c): e = exposures(f); return c * e.diff().abs()
months = F.index; start_eval = pd.Timestamp("2017-01-31"); end = pd.Timestamp("2026-10-31")  # rnext necesita t+1 <= 2026-11
refits = [m for m in months if m.month == 1 and m >= start_eval]
def ann(s): return s.mean() * 12, s.std() * np.sqrt(12)
def fit_weights(window_idx, c, fsub):
    """Devuelve (w, inv, L) usando solo meses < refit. fsub: DataFrame de forecasts."""
    sig, inv, pnl_net = [], {}, {}
    for r in fsub.columns:
        f = fsub[r]; g = pnl_gross(f).loc[window_idx].dropna()
        if len(g) < 24: continue                                      # disponibilidad (no performance)
        inv[r] = g.sum() < 0                                           # paso 1: signo con P&L pre-costo
        ff = -f if inv[r] else f
        pnl_net[r] = (pnl_gross(ff) - turn_cost(ff, c)).loc[window_idx].dropna()   # paso 2
    if not pnl_net: return {}, {}, 0.0
    P = pd.DataFrame(pnl_net).dropna()
    if len(P) < 24: return {}, {}, 0.0
    vols = P.std() * np.sqrt(12); sr = P.mean() * 12 / vols
    mu = (0.5 * sr + 0.5 * sr.mean()) * vols                           # shrink de SR 0.5
    C = P.corr().values; k = len(P.columns); avg = (C.sum() - k) / (k * (k - 1)) if k > 1 else 0
    Cs = 0.25 * C + 0.75 * (np.full((k, k), avg) + (1 - avg) * np.eye(k))   # shrink corr 0.75 (SUPUESTO)
    S = Cs * np.outer(vols.values, vols.values)
    def obj(w): return -(w @ mu.values) / np.sqrt(max(w @ S @ w, 1e-12))
    best = minimize(obj, np.full(k, 1 / k), bounds=[(0, 1)] * k, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    w = pd.Series(best.x, index=P.columns).where(lambda s: s > 1e-4, 0.0)
    comb = (P * w).sum(axis=1); L = min(3.0, 0.10 / (comb.std() * np.sqrt(12))) if comb.std() > 0 else 0.0
    return w.to_dict(), inv, L
def backtest(cols, c, long_only=False):
    fsub = F[cols]; exp = pd.Series(0.0, index=months); W = {}
    for i, rf in enumerate(refits):
        nxt = refits[i + 1] if i + 1 < len(refits) else months[-1] + pd.offsets.MonthEnd(1)
        widx = months[months < rf]
        w, inv, L = fit_weights(widx, c, fsub); W[rf] = (w, inv, L)
        if not w: continue
        f = sum(wi * (-fsub[r] if inv[r] else fsub[r]) for r, wi in w.items())
        e = L * exposures(f)
        exp.loc[(months >= rf) & (months < nxt)] = e.loc[(months >= rf) & (months < nxt)]
    if long_only: exp = exp.clip(lower=0)
    pnl = (exp * rnext - c * exp.diff().abs()).loc[start_eval:end]
    return pnl, exp.loc[start_eval:end], W
def stats(p, e=None):
    m, v = ann(p); sr = m / v if v > 0 else np.nan; cum = (1 + p).cumprod(); dd = (cum / cum.cummax() - 1).min()
    n = len(p) / 12; se = np.sqrt((1 + 0.5 * sr ** 2) / n) if v > 0 else np.nan
    return dict(ret_ann=m, vol=v, sharpe=sr, se_sharpe=se, maxdd=dd, turnover=(e.diff().abs().sum() / n if e is not None else np.nan), n_months=len(p))
sets = {"A_TCR+CANJE": [r for r in rules if r.startswith(("TCR", "CANJE"))],
        "B_MOM+VALP": [r for r in rules if r.startswith(("MOM", "VALP"))],
        "C_TODAS(14)": rules}
out = []
for nm, cols in sets.items():
    for c in (0.0, 0.003, 0.01):
        for lo in (False, True):
            p, e, W = backtest(cols, c, lo); s = stats(p, e); s.update(set=nm, cost_bps=c * 1e4, long_only=lo); out.append(s)
# benchmarks (misma escala de exposicion)
bh = ret.shift(-1).loc[start_eval:end]; s = stats(bh); s.update(set="BuyHold_USD (sin escalar)", cost_bps=0, long_only=True); out.append(s)
e_const = scale.loc[start_eval:end]; p = e_const * rnext.loc[start_eval:end] - 0.003 * e_const.diff().abs()
s = stats(p, e_const); s.update(set="Larga constante vol-target15%", cost_bps=30, long_only=True); out.append(s)
# reglas individuales con la misma logica de signo (P&L pre-costo ventana previa), un peso =1
indiv = []
for r in rules:
    pn = pd.Series(0.0, index=months)
    for i, rf in enumerate(refits):
        nxt = refits[i + 1] if i + 1 < len(refits) else months[-1] + pd.offsets.MonthEnd(1); widx = months[months < rf]
        g = pnl_gross(F[r]).loc[widx].dropna()
        if len(g) < 24: continue
        sgn = -1 if g.sum() < 0 else 1; msk = (months >= rf) & (months < nxt); pn.loc[msk] = (sgn * exposures(F[r])).loc[msk]
    pl = (pn * rnext - 0.003 * pn.diff().abs()).loc[start_eval:end]; live = (pn.loc[start_eval:end] != 0)
    s = stats(pl[live], pn.loc[start_eval:end][live]); s.update(set="regla:" + r, cost_bps=30, long_only=False); indiv.append(s)
res = pd.DataFrame(out + indiv); res.to_csv(f"{OUT}/strategy_results.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
print(res[["set", "cost_bps", "long_only", "ret_ann", "vol", "sharpe", "se_sharpe", "maxdd", "turnover", "n_months"]].round(2).to_string())
# pesos finales (reajuste con todos los datos hasta 2026-11)
W = {}
for nm in ["C_TODAS(14)", "A_TCR+CANJE"]:
    w, inv, L = fit_weights(months, 0.003, F[sets[nm]]); W[nm] = (pd.Series(w).round(3), {k: v for k, v in inv.items() if v}, round(L, 2))
    print("\nPesos finales", nm, "| L =", W[nm][2]); print(W[nm][0][W[nm][0] > 0].to_string(), "\ninvertidas:", list(W[nm][1].keys()))
