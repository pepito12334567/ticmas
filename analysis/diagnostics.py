"""Diagnosticos de robustez. Reusa run_tests.py (exec) para tener X, Y, START."""
import sys, warnings; warnings.filterwarnings("ignore")
sys.argv = ["x", sys.argv[1], sys.argv[2]]
src = open(__file__.replace("diagnostics.py", "run_tests.py")).read().split("# ---------- tests ----------")[0]
exec(src)
import numpy as np, pandas as pd, statsmodels.api as sm
def beta(y, x):
    d = pd.concat([y, x], axis=1).dropna()
    return np.polyfit(d.iloc[:, 1], d.iloc[:, 0], 1)[0] if len(d) > 12 else np.nan
def perm(y, x, h, minshift=18):
    d = pd.concat([y, x], axis=1).dropna(); n = len(d); yv, xv = d.iloc[:, 0].values, d.iloc[:, 1].values
    b0 = np.polyfit(xv, yv, 1)[0]; bs = [np.polyfit(xv, np.roll(yv, s), 1)[0] for s in range(minshift, n - minshift)]
    bs = np.array(bs); return b0, (bs >= b0).mean(), (bs <= b0).mean(), len(bs)
rows = []
sel = [("TCR:ITCRM:z_exp", "TCR"), ("TCR:ITCRM:dev36", "TCR"), ("CANJE:z_exp", "CANJE")]
tg = [f"{k}_{h}m" for h in (3, 12) for k in ("retUSD", "logvol")] + ["mdd_3m", "mdd_12m"]
for xn, fam in sel:
    xe = X[xn][X[xn].index >= START[fam]]
    for yn in tg:
        h = int(yn.split("_")[1][:-1]); y = Y[yn]
        b0, p_hi, p_lo, ns = perm(y, xe, h)
        d = pd.concat([y, xe], axis=1).dropna(); no = d.iloc[::h]                       # (b) no superpuestas
        bn = beta(no.iloc[:, 0], no.iloc[:, 1])
        cut = {"TCR": "2020-01-01", "CANJE": "2023-12-01"}[fam]
        b1 = beta(y[(y.index < cut)], xe[xe.index < cut]); b2 = beta(y[y.index >= cut], xe[xe.index >= cut])
        rows.append(dict(x=xn, y=yn, beta=b0, p_perm_pos=p_hi, p_perm_neg=p_lo, n_shifts=ns, n_nonoverlap=len(no), beta_nonov=bn, beta_pre=b1, beta_post=b2))
out = pd.DataFrame(rows); out.to_csv(f"{OUT}/diagnostics.csv", index=False)
pd.set_option("display.width", 250); print(out.round(3).to_string())
# nº de ventanas independientes
print("\nMeses con x valido TCR:", int(X['TCR:ITCRM:z_exp'][X['TCR:ITCRM:z_exp'].index >= START['TCR']].notna().sum()), "| CANJE:", int(X['CANJE:z_exp'][X['CANJE:z_exp'].index >= START['CANJE']].notna().sum()))
# nivel medio de las series por sub-periodos (contexto)
print(X["CANJE:level"].resample("YE").mean().round(3).to_string())
