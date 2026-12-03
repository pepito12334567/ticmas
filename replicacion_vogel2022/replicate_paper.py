"""Replica (parcial) de Vogel (2022), 'Long-Only Value Investing: Does Size Matter?' (JBIS).
Usa la robustez #5 del paper: portafolios 2x3 de Ken French (B/M, E/P, CF/P ~ FCF/P).
Large-cap value EW  = BIG  alto-tercil, equal-weighted
Small-cap value VW  = SMALL alto-tercil, value-weighted
Small-cap value EW  = SMALL alto-tercil, equal-weighted
"""
import io, numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
S="/tmp/claude-0/-home-user-ticmas/dda51659-6426-5102-8b21-3ad4c4145dd5/scratchpad/"; X=S+"data/x/"; O=S+"out/"

def monthly_block(path, nth):
    L=open(path).read().splitlines()
    idx=[k for k,l in enumerate(L) if "Returns -- Monthly" in l][nth]
    hdr=L[idx+1]; rows=[]
    for l in L[idx+2:]:
        if not l.strip(): break
        rows.append(l)
    d=pd.read_csv(io.StringIO("x"+hdr+"\n"+"\n".join(rows)),index_col=0)
    d.index=pd.to_datetime(d.index.astype(str),format="%Y%m"); d.columns=[c.strip() for c in d.columns]
    return d.replace([-99.99,-999],np.nan)/100
def factor_block(path, first_col):
    L=open(path).read().splitlines()
    i=[k for k,l in enumerate(L) if l.strip().startswith(","+first_col)][0]; rows=[]
    for l in L[i+1:]:
        t=l.split(",")[0].strip()
        if len(t)!=6 or not t.isdigit(): break
        rows.append(l)
    d=pd.read_csv(io.StringIO(L[i]+"\n"+"\n".join(rows)),index_col=0)
    d.index=pd.to_datetime(d.index.astype(str),format="%Y%m"); d.columns=[c.strip() for c in d.columns]
    return d.replace([-99.99,-999],np.nan)/100

files={"E/P":"6_Portfolios_ME_EP_2x3.csv","B/M":"6_Portfolios_2x3.csv","CF/P (~FCF/P)":"6_Portfolios_ME_CFP_2x3.csv"}
M=list(files)
LG,SV,SE={}, {}, {}
for m,f in files.items():
    vw=monthly_block(X+f,0); ew=monthly_block(X+f,1)
    LG[m]=ew.iloc[:,5]   # BIG high, EW
    SV[m]=vw.iloc[:,2]   # SMALL high, VW
    SE[m]=ew.iloc[:,2]   # SMALL high, EW
LG,SV,SE=[pd.DataFrame(d) for d in (LG,SV,SE)]
F5=factor_block(X+"F-F_Research_Data_5_Factors_2x3.csv","Mkt-RF")
MOM=factor_block(X+"F-F_Momentum_Factor.csv","Mom").rename(columns={"Mom":"UMD"})
FAC=F5.join(MOM,how="inner")
print("Rangos:",LG.dropna().index[[0,-1]].tolist(),FAC.index[[0,-1]].tolist())

def pct(x): return "—" if pd.isna(x) else f"{x*100:.2f}%"
def stars(p): return "**" if p<.01 else "*" if p<.05 else ""

def exhibit2(a,b,name):
    """a,b: slices de fechas. Devuelve filas formateadas estilo Exhibit 2 + objeto con numeros."""
    sl=slice(a,b); lg,sv,se=LG[sl],SV[sl],SE[sl]
    rows=[]; hdr=["","E/P","EBIT/TEV","B/M","FCF/P (CF/P)","Composite","Average"]
    def line(label,ser,fmt):
        vals=[fmt(ser[m]) if m in ser else "n/d" for m in ["E/P","EBIT/TEV","B/M","CF/P (~FCF/P)","Composite"]]
        return vals
    def panel(title,df):
        mean=df.mean(); avg=mean.mean()
        v=[pct(mean["E/P"]),"n/d",pct(mean["B/M"]),pct(mean["CF/P (~FCF/P)"]),"n/d",pct(avg)]
        return [(title,"h"),(["Tercile Monthly Return"]+v,"r")]
    rows+=panel("Panel A: Large-Cap EW",lg)+panel("Panel B: Small-Cap VW",sv)+panel("Panel C: Small-Cap EW",se)
    res={}
    for tag,sm_,L in (("D",sv,"Large EW vs Small VW"),("E",se,"Large EW vs Small EW")):
        rows.append((f"Panel {tag}: Paired t-test, {L}",'h'))
        p=[];t=[];d=[]
        for m in M:
            x=pd.concat([lg[m],sm_[m]],axis=1).dropna(); r=stats.ttest_rel(x.iloc[:,0],x.iloc[:,1])
            p.append(r.pvalue);t.append(r.statistic);d.append((x.iloc[:,0]-x.iloc[:,1]).mean())
        res[tag]=(p,t,d)
        f=lambda L_:[L_[0],"n/d",L_[1],L_[2],"n/d",""]
        rows.append((["Tercile p-value"]+[f"{v:.3f}"if v is not None else "" for v in []]+[f"{p[0]:.3f}","n/d",f"{p[1]:.3f}",f"{p[2]:.3f}","n/d",""],"r"))
        rows.append((["Tercile t-stat (L−S)"]+[f"{t[0]:.2f}","n/d",f"{t[1]:.2f}",f"{t[2]:.2f}","n/d",""],"r"))
        rows.append((["Mean diff. L−S (monthly)"]+[pct(d[0]),"n/d",pct(d[1]),pct(d[2]),"n/d",pct(np.mean(d))],"r"))
    return hdr,rows,res

def draw(hdr,rows,title,note,fn,widths=None):
    fig,ax=plt.subplots(figsize=(11,0.34*len(rows)+2.6)); ax.axis("off")
    cells=[r[0] if r[1]=="r" else [r[0]]+[""]*(len(hdr)-1) for r in rows]
    tb=ax.table(cellText=cells,colLabels=hdr,loc="upper center",cellLoc="center",colWidths=widths)
    tb.auto_set_font_size(False); tb.set_fontsize(8.5); tb.scale(1,1.35)
    for (r,c),cell in tb.get_celld().items():
        cell.set_edgecolor("white"); 
        if r==0: cell.set_text_props(weight="bold"); cell.set_facecolor("#e8e8f4")
        elif rows[r-1][1]=="h": cell.set_text_props(weight="bold"); cell.set_facecolor("#f4f4fa"); 
        if c==0 and r>0: cell._loc="left"; cell.set_text_props(ha="left")
    ax.set_title(title,fontsize=11,loc="left",color="#2b2b6b",weight="bold")
    fig.text(0.01,0.02,note,fontsize=7,wrap=True,va="top"); plt.savefig(fn,dpi=150,bbox_inches="tight"); plt.close()

note_common=("Datos: Ken French Data Library (carteras 2x3 ME×{B/M,E/P,CF/P}; CRSP 202609). Tercil superior de valor. Large-cap EW = BIG alto, equal-weighted; "
 "Small VW/EW = SMALL alto, value-/equal-weighted. n/d = no disponible en la librería de French (EBIT/TEV y composite del paper). "
 "Test pareado = t-test sobre diferencias mensuales. Cortes NYSE 50% y cortes de valor NYSE independientes; incluye microcaps (distinto al paper principal).")
PER=[("1973-07","2020-12","Exhibit 2 (réplica): Performance de carteras de valor de EE.UU., 1973-07 a 2020-12 [muestra del paper]","ex2_full"),
     ("1973-07","1997-03","Exhibit 8 (réplica): primera mitad, 1973-07 a 1997-03","ex8_first"),
     ("1997-04","2020-12","Exhibit 9 (réplica): segunda mitad, 1997-04 a 2020-12","ex9_second"),
     ("1973-07","2026-09","Extensión: 1973-07 a 2026-09 (datos disponibles hoy)","ex2_ext")]
allres={}
for a,b,t,fn in PER:
    hdr,rows,res=exhibit2(a,b,fn); allres[fn]=(rows,res)
    draw(hdr,rows,t,note_common,O+fn+".png",[.42,.09,.09,.09,.13,.09,.09])

# ---- Exhibit 5: L/S = large EW - small VW (largo large EW, corto small VW), periodo del paper
def ex5(a,b):
    ls=(LG-SV)[a:b]; f=FAC[a:b]
    mods={"Six-Factor":["Mkt-RF","SMB","HML","RMW","CMA","UMD"],"Five-Factor":["Mkt-RF","SMB","HML","RMW","CMA"],"Four-Factor (Carhart)":["Mkt-RF","SMB","HML","UMD"]}
    out={}
    for m in M:
        y=ls[m]-0; 
        for k,c in mods.items():
            d=pd.concat([y,f[c]],axis=1).dropna(); r=sm.OLS(d.iloc[:,0],sm.add_constant(d[c])).fit(); out[(m,k)]=r
    rows=[("Panel A: Tercile L/S Monthly Alpha",'h')]
    for k in mods:
        rows.append(([f"Monthly {k} Alpha"]+[pct(out[(m,k)].params["const"]) for m in M],"r"))
        rows.append((["   p-value"]+[f"{out[(m,k)].pvalues['const']:.3f}" for m in M],"r"))
        rows.append((["   t-stat"]+[f"{out[(m,k)].tvalues['const']:.2f}" for m in M],"r"))
    rows.append((["Monthly Alpha (Hou-Xue-Zhang q)"]+["n/d"]*3,"r"))
    rows.append(("Panel B: L/S Six-Factor Loadings",'h'))
    for fac in mods["Six-Factor"]:
        rows.append(([fac]+[(lambda r:f"{r.params[fac]:.2f}{stars(r.pvalues[fac])}")(out[(m,'Six-Factor')]) if True else "" for m in M],"r"))
    rows.append(("Panel C: Loading p-values (t-stats)",'h'))
    for fac in mods["Six-Factor"]:
        rows.append(([fac]+[f"{out[(m,'Six-Factor')].pvalues[fac]:.3f}  (t={out[(m,'Six-Factor')].tvalues[fac]:.1f})" for m in M],"r"))
    return rows,out
rows5,out5=ex5("1973-07","2020-12")
draw(["","E/P","B/M","CF/P (~FCF/P)"],rows5,"Exhibit 5 (réplica): L/S = Large-Cap value EW − Small-Cap value VW, 1973-07 a 2020-12",
 "OLS simple. Factores FF5 (2x3) + UMD de French. * 5%, ** 1%. HXZ q-factor no disponible en French (n/d). "+note_common,O+"ex5.png",[.34,.22,.22,.22])

# Resumen numerico
for fn,(rows,res) in allres.items():
    print("\n==",fn)
    for r in rows:
        print(r[0] if r[1]=="h" else " | ".join(r[0]))
print("\n== EX5")
for r in rows5: print(r[0] if r[1]=="h" else " | ".join(r[0]))
