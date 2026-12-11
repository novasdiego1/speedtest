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

Errores encontrados y corregidos: precios viejos de Polymarket, retornos logarítmicos en shorts,
y los puntos horarios de Polymarket vienen al inicio de la hora (no al final).
Polymarket retiró el historial de precios de CLOB (HTTP 410); `collect5.py` usa la API v2 (`data-api.polymarket.com/v2/prices-history`):
5 min para eventos de los últimos ~60 días, 30 min hasta ~90, 3 h antes (y con huecos antes de julio). Cada punto es el precio al INICIO del bucket.

El market making en papel en vivo está en `../mm_paper.py` (resultados en `../mm/`, resumen con `../mm_report.py`).
