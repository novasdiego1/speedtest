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

Errores encontrados y corregidos: precios viejos de Polymarket, retornos logarítmicos en shorts,
y los puntos horarios de Polymarket vienen al inicio de la hora (no al final).

El market making en papel en vivo está en `../mm_paper.py` (resultados en `../mm/`, resumen con `../mm_report.py`).

## Market making en papel en Polymarket (7–15 dic 2026)

Simulador `../mm_paper.py`: órdenes virtuales en 20 mercados con recompensas de liquidez, llenados con
trades reales por WebSocket (respetando la cola), recompensa estimada con la fórmula oficial
(contando el libro del NO como competencia, sesgo conservador) y posiciones valoradas al punto medio.
Comparación de variantes: `python3 compare.py` (arrastra el último valor de cada mercado).

| Variante | Total 7–15 dic | Desde que existe 'freno' (10-dic, 118 h) | Peor momento (desde 10-dic) |
|---|---|---|---|
| cerca (35% del spread máx.) | -$942 (TIME Person of the Year: -$1,102) | +$86 | -$19 |
| lejos (70%) | -$518 | -$124 | -$123 |
| freno (cerca + se retira 2 h si el medio se mueve > spread máx. en 30 min) | +$107 | +$110 | -$1 |

Capital comprometido ~US$2,000. Recompensa estimada de 'freno': ~$22/día.
Limitaciones: recompensa estimada, no cobrada; 'freno' no enfrentó un evento como TIME; órdenes
actualizadas cada 45 s (un bot real debe hacerlo en segundos).
Errata: la constante de fin de prueba estaba mal (31-dic); se detuvo a mano el 15-dic.
