import sys, io, numpy as np, pandas as pd, statsmodels.api as sm
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D="/tmp/claude-0/-home-user-ticmas/dda51659-6426-5102-8b21-3ad4c4145dd5/scratchpad/"
def block(path, header_idx_text, nth=0):
    L=open(path).read().splitlines()
    i=[k for k,l in enumerate(L) if header_idx_text in l][nth]
    rows=[];hdr=L[i+1]
    for l in L[i+2:]:
        if not l.strip(): break
        rows.append(l)
    df=pd.read_csv(io.StringIO(hdr+"\n"+"\n".join(rows)),index_col=0)
    df.index=pd.to_datetime(df.index.astype(str),format="%Y%m"); df.columns=[c.strip() for c in df.columns]
    return df.replace([-99.99,-999],np.nan)/100
p=block(D+"data/x/6_Portfolios_2x3.csv","Average Value Weighted Returns -- Monthly")
f=block(D+"data/x/F-F_Research_Data_Factors.csv",",Mkt-RF")if False else None
# factors file has no title line before header; parse manually
L=open(D+"data/x/F-F_Research_Data_Factors.csv").read().splitlines()
i=[k for k,l in enumerate(L) if l.startswith(",Mkt-RF")][0]
rows=[];
for l in L[i+1:]:
    if not l.strip() or not l.strip()[:6].isdigit() or len(l.split(",")[0].strip())!=6: break
    rows.append(l)
f=pd.read_csv(io.StringIO(L[i]+"\n"+"\n".join(rows)),index_col=0)
f.index=pd.to_datetime(f.index.astype(str),format="%Y%m"); f.columns=[c.strip() for c in f.columns]; f/=100
df=p.join(f,how="inner").dropna()
print("Sample:",df.index[0].date(),"->",df.index[-1].date(),len(df),"months")
sl,sm_,sh,bl,bm,bh=[p.columns[k] for k in range(6)]
R=pd.DataFrame({
 "Market":df["Mkt-RF"]+df["RF"],
 "Small (all)":df[[sl,sm_,sh]].mean(axis=1),
 "Big (all)":df[[bl,bm,bh]].mean(axis=1),
 "Small Value":df[sh],
 "Big Value":df[bh],
 "Small Growth":df[sl],"Big Growth":df[bl]})
R["Small Value"]=R["Small Value"]
def stats(r,d,start=None):
    if start: r=r[start:];d=d[start:]
    ex=r-d["RF"]; n=len(r); cagr=(1+r).prod()**(12/n)-1
    vol=r.std()*np.sqrt(12); sharpe=ex.mean()*12/vol
    cum=(1+r).cumprod(); mdd=(cum/cum.cummax()-1).min()
    X=sm.add_constant(d[["Mkt-RF","SMB","HML"]]); m=sm.OLS(ex,X).fit(cov_type="HAC",cov_kwds={"maxlags":6})
    m0=sm.OLS(ex,sm.add_constant(d[["Mkt-RF"]])).fit(cov_type="HAC",cov_kwds={"maxlags":6})
    return {"CAGR":cagr,"Vol":vol,"Sharpe":sharpe,"MaxDD":mdd,
     "t(mean excess)":ex.mean()/ex.std()*np.sqrt(n),
     "CAPM alpha (ann.)":m0.params["const"]*12,"t(CAPM α)":m0.tvalues["const"],
     "FF3 alpha (ann.)":m.params["const"]*12,"t(α)":m.tvalues["const"],
     "MKT β":m.params["Mkt-RF"],"t(MKT)":m.tvalues["Mkt-RF"],
     "SMB β":m.params["SMB"],"t(SMB)":m.tvalues["SMB"],
     "HML β":m.params["HML"],"t(HML)":m.tvalues["HML"],"R²":m.rsquared}
cols=["CAGR","Vol","Sharpe","MaxDD","t(mean excess)","CAPM alpha (ann.)","t(CAPM α)","FF3 alpha (ann.)","t(α)","MKT β","t(MKT)","SMB β","t(SMB)","HML β","t(HML)","R²"]
def run(start,tag):
    T=pd.DataFrame({k:stats(R[k],df,start) for k in R}).T
    T.loc["Market",cols[5:]]=np.nan  # market is the regressor itself: regression degenerate
    # spread: Small Value - Big Value
    sp=R["Small Value"]-R["Big Value"]; sp_d=df.copy()
    X=sm.add_constant(df[["Mkt-RF","SMB","HML"]])[start:] if start else sm.add_constant(df[["Mkt-RF","SMB","HML"]])
    y=sp[start:] if start else sp
    m=sm.OLS(y,X).fit(cov_type="HAC",cov_kwds={"maxlags":6})
    t_diff=y.mean()/y.std()*np.sqrt(len(y))
    sub=f"{(df.index[0] if not start else pd.Timestamp(start)).strftime('%Y-%m')} to {df.index[-1].strftime('%Y-%m')}"
    return T,sub,(y.mean()*12,t_diff,m.params["const"]*12,m.tvalues["const"])
cols=["CAGR","Vol","Sharpe","MaxDD","t(mean excess)","CAPM alpha (ann.)","t(CAPM α)","FF3 alpha (ann.)","t(α)","MKT β","t(MKT)","SMB β","t(SMB)","HML β","t(HML)","R²"]
fig,axes=plt.subplots(2,1,figsize=(15,9)); out=[]
for ax,(start,tag) in zip(axes,[(None,"Full sample"),("1963-07","Post-1963")]):
    T,sub,sp=run(start,tag); T=T[cols]; out.append((tag,sub,T,sp))
    T.to_csv(D+f"out/table_{tag.replace(' ','_')}.csv")
    fm=T.copy()
    for c in cols:
        if False: pass
        elif c in("CAGR","Vol","MaxDD","CAPM alpha (ann.)","FF3 alpha (ann.)"): fm[c]=T[c].map(lambda x:"—" if pd.isna(x) else f"{x*100:.2f}%")
        elif c in("Sharpe","R²","MKT β","SMB β","HML β"): fm[c]=T[c].map(lambda x:"—" if pd.isna(x) else f"{x:.2f}")
        else: fm[c]=T[c].map(lambda x:"—" if pd.isna(x) else f"({x:.2f})")
    ax.axis("off"); ax.set_title(f"{tag} ({sub}) — long-only, value-weighted; t-stats Newey-West (6 lags)\nSmall Value−Big Value (long-short): mean {sp[0]*100:.2f}%/yr t={sp[1]:.2f}; FF3 α {sp[2]*100:.2f}% t={sp[3]:.2f}",fontsize=10,loc="left")
    tb=ax.table(cellText=fm.values,rowLabels=fm.index,colLabels=fm.columns,loc="center",cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(7.5); tb.scale(1,1.5)
plt.tight_layout(); plt.savefig(D+"out/comparison_table.png",dpi=150)
for tag,sub,T,sp in out:
    print("\n==",tag,sub); print(T.round(3).to_string()); print("SV-BV spread: mean %.2f%% t=%.2f | FF3 alpha %.2f%% t=%.2f"%(sp[0]*100,sp[1],sp[2]*100,sp[3]))
(1+R["1963-07":]).cumprod().plot(logy=True,figsize=(10,5),title="Growth of $1 since 1963-07 (log)"); plt.savefig(D+"out/growth.png",dpi=130)
