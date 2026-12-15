# pmbot — market making con recompensas de liquidez en Polymarket

Bot que cobra las recompensas de liquidez de Polymarket poniendo órdenes de compra y venta cerca del
precio medio, con las reglas que salieron de la prueba en papel del 7 al 15 de diciembre de 2026
(ver `../analisis/README.md`).

## Reglas

| Regla | Valor por defecto | Variable |
|---|---|---|
| Freno: si el medio se mueve más que el spread máximo en 30 min, se retira 2 h de ese mercado | 1.0 × spread, 30 min, 2 h | `FRENO_MOVE_FRAC`, `FRENO_WIN`, `FRENO_PAUSE` |
| Sin mercados con anuncios o eventos programados (premios, elecciones, datos macro, aranceles, GPUs, deportes…) | lista en `config.py` | `EXCLUDE_KW` |
| Sin mercados que cierran en menos de 7 días; se retira 2 días antes del cierre | 7 días | `MIN_DAYS_TO_END` |
| Refresco del libro y de las órdenes | cada 3 s, o al instante si el WebSocket avisa un cambio | `LOOP_SEC` |
| Distancia al medio | 35% del spread máximo | `OFFSET_FRAC` |
| Tamaño | el mínimo que pide la recompensa (y solo mercados con mínimo ≤ 120) | `MAX_MIN_SIZE` |
| Tope de inventario por mercado | 2 × tamaño mínimo | `INV_CAP_MULT` |
| Capital y mercados | $300, hasta 4 mercados | `CAPITAL`, `MAX_MARKETS` |
| Tope de pérdida diario (sin contar recompensas) | -$15: se detiene hasta el siguiente día UTC | `DAILY_STOP` |
| Tope de pérdida total | -$50: se detiene y crea `bot_data/KILL_<modo>` | `TOTAL_STOP` |

## Modo papel (por defecto)

```bash
pip install requests websocket-client
python -m pmbot.main            # corre indefinidamente
```

Escribe en `bot_data/`: `state_paper.json`, `fills_paper.csv` (llenados) y `snap_paper.csv`
(una foto por minuto: medio, inventario, P&L, recompensa estimada del día, pausas).

## Modo real (dinero de verdad)

No corre en real a menos que estén las cuatro variables. Las llaves solo se leen del entorno.

```bash
pip install polymarket-client requests websocket-client   # Python >= 3.11
export MODE=live
export CONFIRM_LIVE=si
export POLYMARKET_PRIVATE_KEY=...        # la llave de tu wallet de Polymarket
export POLYMARKET_WALLET=0x...           # la dirección que tiene las posiciones (para reconciliar)
export CAPITAL=50 MAX_MARKETS=1          # primera prueba: 1 mercado, poco capital, mirándolo
python -m pmbot.main
```

Antes de dejarlo solo:

1. **El modo real no está probado contra el exchange.** Lo escribí con el SDK oficial (`polymarket-client`,
   `SecureClient.place_limit_order(..., post_only=True)` y `cancel_order`). Si tu wallet es proxy o Safe,
   `SecureClient.create` puede necesitar parámetros extra: revisa "Wallets and Authentication" en la documentación.
2. Primera corrida: 1 mercado, `CAPITAL=50`, mirando la página del mercado y tus órdenes abiertas. Para con Ctrl+C:
   cancela solo las órdenes que el bot creó.
3. Corre en tu servidor (no en GitHub Actions) y desde un país donde Polymarket permita operar:
   los servidores de GitHub están en EE.UU.
4. Cada día compara la recompensa estimada (`snap_live.csv`, columna `recompensa_hoy`) con lo que Polymarket
   te paga (se paga a medianoche UTC). Solo sube el capital si lo pagado llega al 70% de lo estimado y el neto es positivo.

## Servidor (systemd)

```ini
# /etc/systemd/system/pmbot.service
[Service]
WorkingDirectory=/opt/pmbot
EnvironmentFile=/opt/pmbot/.env        # MODE, CONFIRM_LIVE, llaves... (permisos 600)
ExecStart=/usr/bin/python3 -m pmbot.main
Restart=on-failure
KillSignal=SIGTERM                      # al detenerse cancela sus órdenes
```
