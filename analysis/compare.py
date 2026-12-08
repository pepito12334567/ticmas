"""Parte 1: poder explicativo TCR/canje vs momentum y value-proxy. Uso: python3 compare.py <datos> <resultados>"""
import sys, warnings; warnings.filterwarnings("ignore")
sys.argv = ["x", sys.argv[1], sys.argv[2]]
src = open(__file__.replace("compare.py", "run_tests.py")).read().split("rows = []")[0]
exec(src)
import numpy as np, pandas as pd, statsmodels.api as sm
li = np.log(mi_usd)
X["MOM:ret12_1"] = li.shift(1) - li.shift(12)
X["MOM:ret12"] = li - li.shift(12)
X["VALP:neg_ret36"] = -(li - li.shift(36))
X["VALP:neg_ret60"] = -(li - li.shift(60))
START.update({"MOM": "2014-01-31", "VALP": "2013-01-31"})
tg = ["retUSD_3m", "retUSD_6m", "retUSD_12m", "logvol_12m", "mdd_12m"]
def common(x, start): return x[x.index >= start]
def run(preds, start_of, label):
    rows = []
    for xn in preds:
        for yn in tg:
            h = int(yn.split("_")[1][:-1]); xe = common(X[xn], start_of(xn))
            r = nw_ols(Y[yn], xe, h)
            if not r: continue
            o = oos(Y[yn], xe, h) or {}
            rows.append(dict(sample=label, x=xn, y=yn, n=r["n"], beta=r["beta"], t=r["t"], r2=r["r2"], r2_oos=o.get("r2_oos"), cw_p=o.get("cw_p_one")))
    return pd.DataFrame(rows)
allp = [k for k in X if not k.endswith("lag1")]
own = run(allp, lambda x: START.get(x.split(":")[0], "2013-01-31"), "propia")
c1 = run([k for k in allp if k.split(":")[0] in ("TCR", "MOM", "VALP")], lambda x: "2018-01-31", "comun_2018")
c2 = run([k for k in allp if k.split(":")[0] in ("CANJE", "MOM", "VALP")], lambda x: "2020-11-30", "comun_2020-11")
res = pd.concat([own, c1, c2]); res.to_csv(f"{OUT}/compare_explanatory.csv", index=False)
# incremental
inc = []
for fam, start, preds in [("TCR", "2018-01-31", [k for k in allp if k.startswith("TCR")]), ("CANJE", "2020-11-30", [k for k in allp if k.startswith("CANJE")])]:
    ctrl = pd.concat([X["MOM:ret12_1"].rename("mom"), X["VALP:neg_ret36"].rename("val")], axis=1)
    for xn in preds:
        for yn in tg:
            h = int(yn.split("_")[1][:-1]); d = pd.concat([Y[yn].rename("y"), X[xn].rename("x"), ctrl], axis=1); d = d[d.index >= start].dropna()
            if len(d) < 30: continue
            m = sm.OLS(d["y"], sm.add_constant(d[["x", "mom", "val"]])).fit(cov_type="HAC", cov_kwds={"maxlags": h})
            inc.append(dict(x=xn, y=yn, n=len(d), t_x=m.tvalues["x"], t_mom=m.tvalues["mom"], t_val=m.tvalues["val"], r2=m.rsquared))
inc = pd.DataFrame(inc); inc.to_csv(f"{OUT}/compare_incremental.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
for lab in ["comun_2018", "comun_2020-11"]:
    s = res[res["sample"] == lab]
    for m_ in ["t", "r2", "r2_oos"]:
        print(f"\n== {lab} :: {m_}"); print(s.pivot(index="x", columns="y", values=m_)[tg].round(2).to_string())
print("\n== incremental (t del predictor controlando MOM12_1 y VALP36)"); print(inc.pivot(index="x", columns="y", values="t_x")[tg].round(1).to_string())
