# Análisis de hipótesis

Scripts que prueban si hay ventaja real en Polymarket, Kalshi y cripto. Todos usan la misma regla:
partición por tiempo 50% entrenamiento / 20% validación / 30% holdout, clúster por evento o día,
y costos incluidos. Ver `common.py` y `panel.py`.

## Cómo correrlos

```bash
pip install pandas numpy scikit-learn
cd analisis
python h_a_longshot.py ../data            # ronda 1 (carpeta data/)
python n1_new_markets.py ../data2/data-pm_new
python n2_kalshi_pm.py ../data4/sports_lite
python n3_listings.py ../data2/data-wide
python n4_smallcaps.py ../data2/data-wide
python n5_m5_maker.py ../data2/data-m5
python w1_selftest.py                      # prueba con datos sintéticos (debe decir SELFTEST OK)
python w1_weather_madrid.py ../data5/weather_madrid   # datos: collect5.py en GitHub Actions (rama pm-weather-madrid)
```

`panel.py` arma el panel horario (ruta por defecto `/home/claude/data`; ajústala si corres en otro lado).

## Resultados (7-dic-2026)

| Script | Hipótesis | Resultado |
|---|---|---|
| h_a | Sesgo longshot en Polymarket | Falla validación |
| h_b | Strikes de BTC vs modelo lognormal | Era precio viejo; corregido, pierde |
| h_c | Funding extremo contrario | Pierde neto de comisiones |
| h_d | Reversión en Polymarket | Pasa raspando; depende de pocos golpes grandes |
| h_e | Tendencia/momentum cripto | Falla |
| p1–p4 | Secuencias, adelantos, horas de la semana, temperatura de Polymarket | Ruido o se desvanece |
| p5 | Modelo combinado (top 20, 4h) | Frágil: muere con 1h de retraso o más comisión |
| n1 | Mercados nuevos (el "Sí" sobrevalorado al abrir) | Real en 2024–25, desaparece en 2026 |
| n2 | Kalshi vs Polymarket | Era desfase de 1h en timestamps; corregido, nada |
| n3 | Short a listados nuevos de Binance | Justo (holdout +4.7%, t=1.9) y colas de pérdida enormes |
| n4 / r_short_pumps | Short a subidones en monedas chicas | Era sesgo por usar retornos log en shorts; corregido, nada |
| n5 | Modelo 5m con órdenes límite | Señal 3x menor que comisiones; maker sufre selección adversa |
| w1 | Temperatura máxima en Madrid (Polymarket) vs pronóstico ECMWF/GFS/ICON | Ninguna de 36 configuraciones pasa entrenamiento+validación; mezclar el modelo con el precio empeora el log-loss. El mercado ya sabe más que 3 modelos globales gratis. Holdout sin abrir. Muestra: 1 ciudad, ~157 días con precios usables (jul–dic 2026) |
| w3 | Madrid, mismo día: rangos que el METAR ya volvió imposibles (`w3_nowcast.py`, METAR completo de Ogimet) | Rangos imposibles que ganaron: 0 de 3,870. Solo ~0.5% se cotizan a 2c o más (fila en la que se compra "No" a 97-99c): 15 compras en 13 días, 100% aciertos, ~18c por acción, pero sin llegar a 30 compras/20 días y con precio "estado", no ejecutable. Familia "rango fijo" (desde las 17h): -35% por compra, t=-4.2 (mi frecuencia histórica sobreestimaba; el mercado estaba mejor calibrado). Sin edge escalable. Muestra: 88 días, 1 ciudad |
| g1 | Polymarket GPU: escalera "precio promedio de diciembre" H100/H200/B200 vs promedio parcial de Ornn (`g1_gpu_escalera.py`) | El mercado implica casi exactamente el centro neutral (H100: 2.922 vs 2.926 ya conocido) y una dispersión (0.133) parecida a la histórica (0.119). No hay edge visible; no es backtesteable (0 meses resueltos con escalera). Queda como seguimiento en papel |
| w3b | Rangos imposibles/seguros por METAR en 48 ciudades de Polymarket (`w3b_cities.py`; datos en `data7/`) | Pasa la regla escrita (330 compras, 50 días, +49%, t=4.3) pero es artefacto: 93% de las señales desaparecen en el siguiente punto de precio. Con precios de 5 min (desde 13-oct) da +1.5% por compra, t=0.2; comprando en el siguiente punto, -22% (t=-1.2). Sin edge ejecutable |
| f1 | Carry de funding delta-neutral (spot largo + perp corto) en Hyperliquid, 20 monedas, 2023-2026 (`f1_funding_carry.py`) | Datos: 2-dic-2023 a 7-dic-2026 (3 años). Funding medio del conjunto: 67% (solo dic-2023, 30 días), 26% (2024), 6% (2025), 2.5% (2026). Train 20% APR sobre capital, validación 3%, holdout 0.9%. El carry murió con el régimen; no alcanza hoy. Útil como alerta si el funding vuelve a >20% |
| s1 | Suma de probabilidades de los rangos de un evento de Madrid (negRisk) | Mediana +0.4c a +1.1c sobre 1; desvíos de ±20-30c son precios viejos, no ejecutables. Sin libro de órdenes no se puede probar |
| live_dead | Registrador en vivo (solo lectura) de libros de órdenes de rangos imposibles, 47 ciudades (`../live_dead_recorder.py`, `live_dead_report.py`; datos en `data8/`) | Primera hora (08:50-09:43 UTC): 150-165 rangos imposibles por ciclo y NINGUNO con compradores de Sí en el libro. Corrida completa (11-dic, 5.5 h, 444 ciclos): media 172 rangos imposibles por ciclo (máx 188) y 0% de ciclos con costo del No <= 0.99. Nada ejecutable: el mercado ya los retira o no hay compradores. Familia cerrada |
| nr1 | Arbitraje de conjunto completo en eventos negRisk de Polymarket con libros en vivo, solo lectura (`../negrisk_recorder.py`, `nr1_report.py`; datos en `data10/negrisk2`) | 12-13-dic, 5.5 h, 330 ciclos, ~464 eventos y ~6,700 libros por ciclo. Lado "comprar todos los No": 0 filas con ganancia >= 2c. Lado "comprar todos los Sí": 7 episodios en 4 eventos que pasan 2c y tamaño >= 20, todos con cierre lejano (Suiza jun-2027, 2028 elecciones): rendimiento anualizado mediano 2%, el mejor 5%. Criterio (>= 20 episodios y >= 15% anual) no se cumple. Mercado ajustado; sin edge |
| inc1 | Ingreso pasivo: boveda HLP de Hyperliquid (`inc1_hlp.py`, datos en `data11/income/`; puntos cada ~7-14 días) | Ago-2023 a dic-2026: 90% de los meses positivos, +79% (2024), +19% (2025), +9.9% (2026): el rendimiento viene cayendo con el TVL ($138M). Últimos 365 d +10.3% anualizado, últimos 90 d +9.0%. Peor caída -5.8% (nov-dic 2023; desde 2024 la peor es -0.8%) pero con puntos espaciados la real pudo ser mayor. Criterio fijado antes (caída <= 5%) NO se cumple por esa caída de 2023. Pools de stablecoins (DeFiLlama, foto de hoy): 6-8% en pools grandes de crédito/RWA, 12-38% en pools chicos: ese extra es riesgo de contrato/depeg/contraparte, no ventaja |

Errores encontrados y corregidos: precios viejos de Polymarket, retornos logarítmicos en shorts,
y los puntos horarios de Polymarket vienen al inicio de la hora (no al final).
Polymarket retiró el historial de precios de CLOB (HTTP 410); `collect5.py` usa la API v2 (`data-api.polymarket.com/v2/prices-history`):
5 min para eventos de los últimos ~60 días, 30 min hasta ~90, 3 h antes (y con huecos antes de julio). Cada punto es el precio al INICIO del bucket.

El market making en papel en vivo está en `../mm_paper.py` (resultados en `../mm/`, resumen con `../mm_report.py`).
