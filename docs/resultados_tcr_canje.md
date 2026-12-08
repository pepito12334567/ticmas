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
