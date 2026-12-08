"""Testea H1 (TCR) y H2 (canje) sobre acciones argentinas. Uso: python3 run_tests.py <dir_datos> <dir_resultados>
Todo predictor en t usa solo información <= t. Signo esperado ex-ante: + (retorno y riesgo)."""
import warnings; warnings.filterwarnings("ignore")
import json, glob, sys, os, numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats
D, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)

# ---------- datos ----------
def fx(n):
    d = pd.DataFrame(json.load(open(f"{D}/{n}.json"))); d["fecha"] = pd.to_datetime(d["fecha"]); return d.set_index("fecha")["venta"].sort_index()
mep, ccl, ofi = fx("mep"), fx("ccl"), fx("oficial")
px = {}
for f in glob.glob(f"{D}/px/*.json"):
    px[os.path.basename(f)[:-5]] = pd.Series({k: v[0] for k, v in json.load(open(f)).items()})
P = pd.DataFrame(px); P.index = pd.to_datetime(P.index); P = P.sort_index()
R = P.pct_change(fill_method=None); R = R.mask(np.log1p(R).abs() > 0.8)          # A2
r_ars = R.mean(axis=1, skipna=True).dropna()
idx_ars = (1 + r_ars).cumprod()
ccl_d = ccl.reindex(idx_ars.index.union(ccl.index)).ffill().reindex(idx_ars.index)
idx_usd = (idx_ars / ccl_d).dropna(); r_usd = idx_usd.pct_change().dropna()
LASTM = pd.Timestamp("2026-11-30")   # B2: se excluye el mes parcial dic-2026
me = lambda s: s.resample("ME").last().loc[:LASTM]
mi_usd, mi_ars = me(idx_usd), me(idx_ars)

xl = pd.read_excel(f"{D}/itcrm.xlsx", sheet_name="ITCRM y bilaterales", header=1)
xl.columns = [str(c).strip() for c in xl.columns]
xl = xl[pd.to_datetime(xl["Período"], errors="coerce").notna()].copy(); xl["Período"] = pd.to_datetime(xl["Período"]); xl = xl.set_index("Período")
itcrm, itcrb_us = me(np.log(xl["ITCRM"].astype(float))), me(np.log(xl["ITCRB Estados Unidos"].astype(float)))

# ---------- predictores (solo pasado) ----------
def zexp(s, minn=24):
    m = s.expanding(minn).mean(); sd = s.expanding(minn).std(); return (s - m) / sd
def dev(s, w): return s - s.rolling(w).mean()
X = {}
for nm, s in [("ITCRM", itcrm), ("ITCRB_US", itcrb_us)]:
    X[f"TCR:{nm}:z_exp"] = zexp(s)
    for w in (36, 60, 120): X[f"TCR:{nm}:dev{w}"] = dev(s, w)
X["TCR:ITCRM:z_exp_lag1"] = X["TCR:ITCRM:z_exp"].shift(1)
X["TCR:ITCRB_US:z_exp_lag1"] = X["TCR:ITCRB_US:z_exp"].shift(1)
canje_m = (ccl / mep - 1).dropna().resample("ME").mean().loc[:LASTM]
brecha_m = (ccl / ofi - 1).dropna().resample("ME").mean().loc[:LASTM]
canje_m = canje_m[canje_m.index >= "2018-10-31"]
X["CANJE:level"] = canje_m
X["CANJE:avg3"] = canje_m.rolling(3).mean()
X["CANJE:z_exp"] = zexp(canje_m)
BRZ = zexp(brecha_m[brecha_m.index >= "2018-10-31"])
START = {"TCR": "2013-01-31", "CANJE": "2020-10-31"}                           # A1 (eval desde 2013-01 / 2020-11 => x en 2020-10 predice 2020-11+)

# ---------- objetivos ----------
H = (1, 3, 6, 12)
dates = mi_usd.index
def window_stats(t, h):
    i = dates.get_loc(t)
    if i + h >= len(dates): return None
    a, b = dates[i], dates[i + h]
    rr = r_usd[(r_usd.index > a) & (r_usd.index <= b)]
    path = np.concatenate([[1.0], (1 + rr).cumprod().values])
    return np.log(rr.std() * np.sqrt(252)), -(path / np.maximum.accumulate(path) - 1).min()
Y = {}
for h in H:
    Y[f"retUSD_{h}m"] = np.log(mi_usd.shift(-h) / mi_usd)
    Y[f"retARS_{h}m"] = np.log(mi_ars.shift(-h) / mi_ars)
    ws = {t: window_stats(t, h) for t in dates}
    Y[f"logvol_{h}m"] = pd.Series({t: (v[0] if v else np.nan) for t, v in ws.items()})
    if h in (3, 12): Y[f"mdd_{h}m"] = pd.Series({t: (v[1] if v else np.nan) for t, v in ws.items()})
horizon = lambda y: int(y.split("_")[1][:-1])

# ---------- tests ----------
def nw_ols(y, x, h, ctrl=None):
    d = pd.concat([y, x] + ([ctrl] if ctrl is not None else []), axis=1).dropna()
    if len(d) < 30: return None
    m = sm.OLS(d.iloc[:, 0], sm.add_constant(d.iloc[:, 1:])).fit(cov_type="HAC", cov_kwds={"maxlags": h})
    b, t = m.params.iloc[1], m.tvalues.iloc[1]
    return dict(n=len(d), beta=b, t=t, p_one=stats.norm.sf(t), r2=m.rsquared)

def oos(y, x, h, minobs=36):
    d = pd.concat([y, x], axis=1).dropna(); d.columns = ["y", "x"]; ix = list(d.index)
    allm = list(dates); fe, me_, cw = [], [], []
    for t in ix:
        # solo pares cuyo resultado ya se conocia en t: fecha s con s+h <= t
        pos = allm.index(t); known = [s for s in ix if allm.index(s) + h <= pos]
        if len(known) < minobs: continue
        tr = d.loc[known]; m = sm.OLS(tr["y"], sm.add_constant(tr["x"])).fit()
        yhat = m.params["const"] + m.params["x"] * d.loc[t, "x"]; ybar = tr["y"].mean(); yy = d.loc[t, "y"]
        fe.append((yy - yhat) ** 2); me_.append((yy - ybar) ** 2); cw.append((yy - ybar) ** 2 - ((yy - yhat) ** 2 - (ybar - yhat) ** 2))
    if len(fe) < 20: return None
    cw = pd.Series(cw); f = sm.OLS(cw, np.ones(len(cw))).fit(cov_type="HAC", cov_kwds={"maxlags": h})
    return dict(n_oos=len(fe), r2_oos=1 - sum(fe) / sum(me_), cw_t=f.tvalues.iloc[0], cw_p_one=stats.norm.sf(f.tvalues.iloc[0]))

def sort_hl(y, x, h):
    d = pd.concat([y, x], axis=1).dropna(); d.columns = ["y", "x"]
    # tercil expandido: rango de x_t entre los x observados hasta t (con la serie completa del predictor)
    hist = x.dropna(); lab = {}
    for t in d.index:
        past = hist[hist.index <= t]
        if len(past) < 24: continue
        q = (past < past.iloc[-1]).mean(); lab[t] = "H" if q >= 2/3 else ("L" if q <= 1/3 else "M")
    d["g"] = pd.Series(lab); d = d.dropna()
    if (d.g == "H").sum() < 8 or (d.g == "L").sum() < 8: return None
    z = pd.DataFrame({"y": d.y, "hi": (d.g == "H").astype(float), "lo": (d.g == "L").astype(float)})
    m = sm.OLS(z["y"], sm.add_constant(z[["hi", "lo"]])).fit(cov_type="HAC", cov_kwds={"maxlags": h})
    diff = m.params["hi"] - m.params["lo"]; c = np.array([0, 1, -1]); se = np.sqrt(c @ m.cov_params().values @ c)
    return dict(nH=int((d.g == "H").sum()), nL=int((d.g == "L").sum()), meanH=d.y[d.g == "H"].mean(), meanL=d.y[d.g == "L"].mean(), diff=diff, t_diff=diff / se, p_one=stats.norm.sf(diff / se))

rows = []
for xn, xs in X.items():
    fam = xn.split(":")[0]; xs = xs[xs.index >= START[fam]] if False else xs
    for yn, ys in Y.items():
        h = horizon(yn)
        # evaluacion desde START (burn-in A1): x_t con t >= START
        xe = xs[xs.index >= START[fam]]; ye = ys
        r = nw_ols(ye, xe, h)
        if r is None: continue
        r.update(x=xn, y=yn, h=h, fam=fam)
        o = oos(ye, xe, h); r.update(o or {})
        s = sort_hl(ye, xs, h); r.update({f"sort_{k}": v for k, v in (s or {}).items()})
        rows.append(r)
res = pd.DataFrame(rows); res.to_csv(f"{OUT}/grid_full.csv", index=False)

# bivariado canje controlando brecha (A3)
biv = []
for yn, ys in Y.items():
    h = horizon(yn); xe = X["CANJE:z_exp"]; xe = xe[xe.index >= START["CANJE"]]
    r = nw_ols(ys, xe, h, ctrl=BRZ.rename("brecha_z"))
    if r: r.update(y=yn); biv.append(r)
pd.DataFrame(biv).to_csv(f"{OUT}/canje_control_brecha.csv", index=False)
print("muestra: USD idx", mi_usd.index.min().date(), mi_usd.index.max().date(), "| canje", canje_m.index.min().date(), canje_m.index.max().date())
print("filas grid:", len(res))
