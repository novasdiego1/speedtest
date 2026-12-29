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

## Bot pmbot en papel (15–29 dic 2026)

Bot real (`../pmbot/`) en modo papel, capital US$300, hasta 4 mercados, con 'freno', topes de pérdida
(diario -$15, total -$50), filtros de eventos programados y retiro 5 días antes del cierre.
Recompensa estimada con la competencia real del libro (YES + NO espejo), contada solo con el libro sano.
Datos en `../bot_data/` (run 49562550887, 60 tramos).

| Día | Recompensa | P&L posiciones | Neto |
|---|---|---|---|
| 15–18 dic | $4.24 (recalculada) | -$12.86 | -$8.62 |
| 19 dic | $3.59 | +$7.74 | +$11.33 |
| 20 dic | $2.17 | +$13.91 | +$16.08 |
| 21 dic | $1.31 | -$0.33 | +$0.98 |
| 22 dic | $1.77 | -$13.31 | -$11.54 |
| 23 dic | $2.95 | -$2.20 | +$0.75 |
| 24 dic | $0.94 | -$4.89 | -$3.95 |
| 25 dic | $2.13 | -$1.10 | +$1.03 |
| 26 dic | $0.79 | -$6.64 | -$5.85 |
| 27 dic | $0.77 | -$1.44 | -$0.67 |
| 28 dic | $1.47 | +$5.08 | +$6.55 |
| **Total** | **$22.15** | **-$16.04** | **+$6.11** |

141 llenados; un tope diario (26-dic); ningún tope total. P&L marcado al punto medio, con posiciones abiertas al final.

- Recompensa promedio $1.58/día; un solo evento costó $10–13 (Cloudflare -$12.49, Reflection AI -$12.66, Lutnick).
- El neto positivo lo explica un solo mercado (Avengers +$19, suerte); sin él, -$12.89.
- Las tasas altas ($70–120/día) duran minutos: varios mercados bajaron a $1–4/día entre 7 y 60 min después de entrar.
- Participación real en la recompensa: ~0.04%–1.5% del pool. Escalar capital escala recompensa y riesgo por igual.

Conclusión: no hay ventaja que justifique dinero real con este diseño.
