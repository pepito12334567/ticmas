import io, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os
D = os.environ.get("FF_DIR", "/tmp/claude-0/s/674998405493/scratchpad/ff/")
OUT = "/home/user/ticmas/output/"
import os; os.makedirs(OUT, exist_ok=True)

def monthly_block(path, header_start, ncols_hint=None):
    lines = open(path).read().splitlines()
    i = next(k for k, l in enumerate(lines) if header_start in l)
    hdr = lines[i + 1] if lines[i + 1].startswith(",") else lines[i]
    rows = []
    for l in lines[i + 2:]:
        p = l.split(",")
        if not p[0].strip().isdigit() or len(p[0].strip()) != 6:
            break
        rows.append(p)
    df = pd.DataFrame(rows, columns=[c.strip() for c in hdr.split(",")])
    df = df.set_index(df.columns[0]); df.index = pd.PeriodIndex(df.index.str.strip(), freq="M")
    return df.astype(float).replace([-99.99, -999], np.nan) / 100

p25 = monthly_block(D + "25_Portfolios_5x5.csv", "Average Value Weighted Returns -- Monthly")
ff = monthly_block(D + "F-F_Research_Data_Factors.csv", ",Mkt-RF")
p100 = monthly_block(D + "100_Portfolios_10x10.csv", "Average Value Weighted Returns -- Monthly")
s = p25["SMALL HiBM"].rename("Small HiBM quintil (VW)")
d10 = p100["SMALL HiBM"].rename("Small HiBM decil (VW)")
m = (ff["Mkt-RF"] + ff["RF"]).rename("FF Mkt")
rf = ff["RF"]
df = pd.concat([s, d10, m, rf.rename("RF")], axis=1).dropna()

def metrics(r, rf):
    n = len(r); yrs = n / 12
    cum = (1 + r).cumprod(); dd = cum / cum.cummax() - 1
    ex = r - rf
    return {
        "Retorno anual (geom.)": cum.iloc[-1] ** (1 / yrs) - 1,
        "Retorno anual (arit.)": r.mean() * 12,
        "Volatilidad anual": r.std() * np.sqrt(12),
        "Sharpe": ex.mean() / r.std() * np.sqrt(12),
        "Max drawdown": dd.min(),
        "Calmar": (cum.iloc[-1] ** (1 / yrs) - 1) / -dd.min(),
        "Skew mensual": r.skew(),
        "Peor mes": r.min(),
        "Mejor mes": r.max(),
        "% meses +": (r > 0).mean(),
        "Meses": n,
    }

samples = {"Full sample": None, "Desde 1990": "1990-01", "Desde 2000": "2000-01"}
C = {"Small HiBM quintil (VW)": "#c0392b", "Small HiBM decil (VW)": "#e69f00", "FF Mkt": "#2c3e50"}
COLS = list(C)
fig, ax = plt.subplots(3, 3, figsize=(20, 12), constrained_layout=True)
tables = {}
for j, (name, st) in enumerate(samples.items()):
    d = df if st is None else df.loc[st:]
    t = pd.DataFrame({c: metrics(d[c], d["RF"]) for c in COLS})
    tables[name] = t
    per = f"{d.index[0]}–{d.index[-1]}"
    for c in t.columns:
        cum = (1 + d[c]).cumprod()
        ax[0, j].plot(cum.index.to_timestamp(), cum, color=C[c], label=c, lw=1.4)
        dd = cum / cum.cummax() - 1
        ax[1, j].plot(dd.index.to_timestamp(), dd * 100, color=C[c], lw=1.1, label=c)
    ax[0, j].set_yscale("log"); ax[0, j].set_title(f"{name} ({per}) — $1 invertido, escala log")
    ax[0, j].legend(frameon=False); ax[0, j].grid(alpha=.25)
    ax[1, j].set_title("Drawdown (%)"); ax[1, j].grid(alpha=.25)
    keys = ["Retorno anual (geom.)", "Volatilidad anual", "Max drawdown"]
    x = np.arange(len(keys)); w = .27
    for k, c in enumerate(t.columns):
        v = [t.loc[q, c] * 100 for q in keys]
        b = ax[2, j].bar(x + (k - 1) * w, v, w, color=C[c], label=c)
        ax[2, j].bar_label(b, fmt="%.1f", fontsize=8)
    ax[2, j].set_xticks(x, ["Ret. geom. %", "Vol %", "MaxDD %"])
    lab = {"Small HiBM quintil (VW)": "Quintil", "Small HiBM decil (VW)": "Decil", "FF Mkt": "Mkt"}
    sh = "  |  ".join(f"{lab[c]} Sharpe {t.loc['Sharpe', c]:.2f}" for c in t.columns)
    ax[2, j].set_title(sh, fontsize=9); ax[2, j].axhline(0, color="k", lw=.5)
fig.suptitle("Fama-French Small HiBM quintil (5x5 ME1×BM5) y decil (10x10 ME1×BM10), value-weighted, vs FF Mkt (Mkt-RF+RF)", fontsize=14)
fig.savefig(OUT + "small_hibm_vs_mkt.png", dpi=130)

pd.set_option("display.width", 200)
rows = []
for name, t in tables.items():
    t2 = t.copy(); t2.columns = pd.MultiIndex.from_product([[name], t.columns]); rows.append(t2)
T = pd.concat(rows, axis=1)
T.to_csv(OUT + "metricas.csv")
fmt = T.copy().astype(object)
for k in T.index:
    for c in T.columns:
        v = T.loc[k, c]
        fmt.loc[k, c] = f"{v:.0f}" if k == "Meses" else (f"{v:.2f}" if k in ("Sharpe", "Calmar", "Skew mensual") else f"{v*100:.1f}%")
print(fmt.to_string())
print(df.index[0], df.index[-1])
