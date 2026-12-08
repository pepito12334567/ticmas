"""Descarga datos crudos. Uso: python3 fetch_data.py <dir_salida>"""
import json, subprocess, sys, os, time, datetime as dt
from concurrent.futures import ThreadPoolExecutor
out = sys.argv[1]; os.makedirs(out + "/px", exist_ok=True)
TK = ("GGAL YPFD PAMP BMA TXAR ALUA CEPU TGSU2 TGNO4 LOMA EDN TECO2 BYMA SUPV COME CRES MIRG TRAN "
      "VALO AGRO BBAR CVH HARG METR SEMI BPAT PATA GCLA CELU FERR LEDE MOLI IRSA OEST AUSO").split()
def curl(u):
    return subprocess.run(["curl","-sL","-m","40","-A","Mozilla/5.0",u],capture_output=True,text=True).stdout
def fetch(t):
    rows = {}
    for y in range(2012, 2027):
        p1 = int(dt.datetime(y,1,1).timestamp()); p2 = int(dt.datetime(y+1,1,1).timestamp())
        u = f"https://query2.finance.yahoo.com/v8/finance/chart/{t}.BA?period1={p1}&period2={p2}&interval=1d"
        for k in range(4):
            o = curl(u)
            try:
                r = json.loads(o)["chart"]["result"][0]; break
            except Exception:
                time.sleep(2 + 3*k); r = None
        if not r or "timestamp" not in r: continue
        ac = r["indicators"]["adjclose"][0]["adjclose"]; cl = r["indicators"]["quote"][0]["close"]
        for ts, a, c in zip(r["timestamp"], ac, cl):
            if a is not None: rows[dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%d")] = [a, c]
    json.dump(rows, open(f"{out}/px/{t}.json", "w")); return t, len(rows)
with ThreadPoolExecutor(4) as ex:
    for t, n in ex.map(fetch, TK): print(t, n, flush=True)
for name, u in {"mep":"bolsa","ccl":"contadoconliqui","oficial":"oficial"}.items():
    open(f"{out}/{name}.json","w").write(curl(f"https://api.argentinadatos.com/v1/cotizaciones/dolares/{u}"))
subprocess.run(["curl","-sL","-m","90","-A","Mozilla/5.0","-o",f"{out}/itcrm.xlsx",
  "https://www.bcra.gob.ar/Pdfs/PublicacionesEstadisticas/ITCRMSerie.xlsx"])
print("done")
