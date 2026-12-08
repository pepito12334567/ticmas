# Test de H1 (TCR) y H2 (canje) en acciones argentinas — 2026-12-08

NO es un True Backtest de reglas de trading: son regresiones predictivas. Se aplicó del protocolo: registro previo
(`docs/backtest_registry.md`), burn-in, predictores solo con info pasada, todas las variaciones reportadas.
Código: `analysis/` (fetch_data.py, run_tests.py, diagnostics.py). Resultados completos: `analysis/results/*.csv`.

Cartera: igual ponderada de 35 tickers .BA (Yahoo), en USD-CCL. Muestra TCR: 2013-01..2026-11 (166 meses);
canje: 2020-11..2026-11 (~62 obs. con horizonte 12m, ~6 ventanas independientes).

| | Retorno futuro | Riesgo futuro |
|---|---|---|
| H1 TCR alto | NEGATIVO (opuesto a lo esperado). Robusto con desvío vs media de 36/60m (perm. p<1%, OOS R2 +0.24 a 12m, mismo signo en ambas mitades). No significativo con z-score expandido (test principal pre-especificado) | Positivo en vol 1m y MDD 3m, pero vol/MDD a 12m no robusto (cambia de signo entre submuestras) |
| H2 canje alto | POSITIVO (retUSD 12m t~3.8, perm. p<0.04, mismo signo en ambas submuestras). Pocas ventanas independientes | SIN relación con la vol; drawdown máximo MENOR (opuesto a lo esperado) |

Sesgos que quedan: supervivencia (tickers actuales), ITCRM provisorio/revisado (sin vintages), universo de acciones, horizontes, predictores
y método elegidos por mí (en muestra). Comparaciones múltiples: 182 tests, 13 de 170 con Clark-West p<5% (9 esperables por azar).

## Parte 2 — vs momentum 12m y value (proxy), y paso a estrategia (registro E1–E5)

Value: NO hay multiplos historicos (P/E, P/B) en los datos; proxy = -retorno 36m/60m. Momentum = retorno USD t-12..t-1.
Poder explicativo, retorno USD a 12m, muestra comun 2018+ (R2 en muestra / R2 fuera de muestra):
TCR dev36 -0.34 / +0.39 (signo negativo) | MOM12_1 0.25 / +0.15 (signo +) | VALP60 0.40 / +0.11 | VALP36 0.00 / -0.92 | TCR z_exp 0.08 / -0.50.
Canje (muestra 2020-11+): R2 12m 0.22-0.27 vs momentum 0.01 y VALP60 0.37; no hay R2 OOS a 12m (muestra insuficiente).
Controlando MOM y VALP36, el TCR cae a t≈-2 y el canje se mantiene (t≈4-5 a 12m).
Estrategia (True Backtest, 2017-01..2026-11, SR con error estandar ≈0.33, costo 30 bps): TCR+CANJE long-only SR 0.25;
MOM+VALP long-only 0.46; las 14 reglas 0.31; comprar y mantener 0.35; larga constante vol-target 0.27. Ninguna diferencia es
estadisticamente distinguible. Reglas individuales (signo por P&L previo): TCR dev36/dev60 0.50/0.55, MOM12_1 0.46, CANJE ≈0.0.
