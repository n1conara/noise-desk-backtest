# Noise Desk Backtest · NAS100

Backtest en Python de la estrategia intradía **Noise Desk** (Opening Range Breakout + Noise Area) sobre velas de 1 minuto de NAS100, con modelado de costos de ejecución y controles estadísticos contra el sobreajuste.

El objetivo no es "encontrar una estrategia ganadora", sino **medir con rigor si una estrategia publicada sobrevive a costos reales, retraso de ejecución y sesgo de selección**, y reportar el resultado.

**Resultado, en una línea:** en la muestra de entrenamiento la variante base tiene una expectancy de **+0.081 R por trade** (IC 95 % [+0.033, +0.129], 1,392 trades) con spread de 1.0 pt; se reduce a +0.032 R con 5 pts de spread y no hay todavía evidencia fuera de muestra.

---

## Estado del proyecto

- [x] Motor de simulación con autotest (12 casos) y chequeos automáticos de zona horaria
- [x] Backtest in-sample: 2020-02 → 2026-03 (1,524 sesiones)
- [x] Suite de tests con `pytest` (155 tests, datos sintéticos) y prueba de mutación reproducible
- [ ] **Test ciego (out-of-sample):** se ejecutará con datos posteriores a 2026-03-20, sin modificar parámetros
- [x] Panel web en React para visualizar los resultados (`dashboard/`)

> **Todos los resultados de este documento son in-sample. No son evidencia de rentabilidad futura.**

---

## La estrategia que se prueba

Combina dos ideas de investigación más reglas operativas del artículo de origen:

| Componente | Descripción |
|---|---|
| **ORB (paper 1)** | La primera vela de 5 min de la sesión (09:30–09:35 NY) fija la dirección del día. Stop en el extremo opuesto de esa vela. Target configurable (10 veces el riesgo, 10R, en las variantes A y E). |
| **Noise Area (paper 2)** | Para cada franja de 5 min se calcula σ = media de \|close/open_día − 1\| de las últimas 14 sesiones. Banda superior = max(open_hoy, cierre_ayer)·(1 + VM·σ). Banda inferior = min(open_hoy, cierre_ayer)·(1 − VM·σ). |
| **Checks** | Solo se actúa a las :00 y :30 (10:00 a 15:30 NY). Una ruptura cuenta si la vela de 5 min **cierra** fuera de la banda. |
| **Salida por ruido** | En un check posterior, si el cierre vuelve detrás de max(banda, VWAP) (largos) o min(banda, VWAP) (cortos). |
| **Reglas del artículo** | Filtro de costos (spread / 1R), *momentum override* (ruptura contra la primera vela, con stop en la banda o VWAP), breakeven a +3R, hasta 5 trades por día, cierre forzoso a las 15:55 NY. |

Las reglas del último renglón vienen del artículo, **no** de los papers (ver Referencias).

---

## Metodología

Lo que distingue a este backtest de un script de "señal → resultado":

1. **Horarios verificados.** Los datos vienen en hora EET; se convierten a UTC y luego a Nueva York con cambio de horario correcto, incluidas las semanas en que EE. UU. y Europa cambian de hora en fechas distintas. Dos chequeos automáticos detienen la interpretación si algo está corrido: (1) no debe haber velas durante la pausa diaria 17:xx NY, (2) el salto de volatilidad de la apertura debe caer a las 09:30 NY en todos los meses.
2. **Sesiones válidas.** Solo días de mercado cash completos: se excluyen festivos de la NYSE, cierres anticipados y días con menos de 95 % de las velas de 1 min. De 1,589 días candidatos quedan 1,524 sesiones válidas.
3. **Costos con modelo bid/ask.** El precio de 1 min es el precio medio: la compra entra al *ask* (mid + S/2) y la venta al *bid* (mid − S/2); el stop y el target se activan con el lado correcto del libro. El riesgo R se mide con el precio de entrada real. Escenarios de spread: 0 / 1.0 / 2.5 puntos, más un barrido de 0 a 5 con el spread de equilibrio.
4. **Ejecución sobre velas de 1 min.** La entrada ocurre en la apertura de la vela siguiente al check. Si stop y target caen en la misma vela, **gana el stop**. Un *gap* a través del stop se llena en la apertura. Slippage opcional en stops.
5. **Retraso de ejecución.** Se mide el efecto de un retraso de 0 a 15 min entre la señal y el fill (el artículo usa datos retrasados ~10 min).
6. **Doce variantes comparables:**

| ID | Variante |
|---|---|
| A | ORB solo (paper 1), target 10R |
| B | ORB solo, sin target (cierra al final de la sesión) |
| C | Noise solo (paper 2), stop en banda/VWAP, sin target |
| D | Noise solo sin stop duro (paper 2 puro) |
| **E** | **Desk completo tal como en el artículo (override + BE 3R + 10R) — variante base** |
| F | Desk sin breakeven |
| G | Desk sin override |
| H | Desk con target 3R |
| I | Desk con target 5R |
| J | Desk sin target |
| K | Desk con VM 1.5 |
| L | Desk con VM 0.75 |

7. **Estadística.** Expectancy neta por trade en múltiplos de R (spread incluido), intervalo de confianza 95 %, factor de beneficio, drawdown en R, MFE (máximo recorrido a favor), y un **t-stat sobre la serie diaria**, porque los trades del mismo día están correlacionados y el t-stat por trade sería optimista. Las variantes se comparan contra la base en los **mismos días** (prueba pareada).
8. **Reality check.** Bootstrap de días (estilo White, estadístico max-t, 10,000 réplicas) sobre la familia de 12 variantes: responde "¿cuál es la probabilidad de que la *mejor* variante se vea así solo por haber elegido entre 12?".
9. **Test ciego.** Los trades posteriores a `IN_SAMPLE_END_DATE` se reportan aparte y **no** se usan en ninguna tabla de comparación (hay un test automático que lo comprueba).
10. **Verificación del motor.** Al arrancar se ejecutan 12 casos fabricados a mano; si alguno falla, el programa se detiene. Además, la suite de `pytest` (ver más abajo) prueba el motor, las sesiones, el cargador, la estadística y el pipeline completo, incluido un **test de causalidad** (alterar o truncar los datos futuros no cambia ningún trade pasado).

---

## Resultados (in-sample, spread = 1.0 pt)

EV(R) = expectancy neta por trade en múltiplos del riesgo. t(día) = t-stat de la serie de R diarios.

| Variante | Trades | Win rate | EV (R) | IC 95 % | t(día) | MaxDD (R) |
|---|---:|---:|---:|---|---:|---:|
| A · ORB solo 10R | 1,485 | 24.2 % | +0.138 | [+0.017, +0.260] | +2.24 | 33.1 |
| B · ORB solo, sin target | 1,485 | 24.2 % | +0.177 | [+0.038, +0.316] | +2.49 | 43.1 |
| C · Noise solo, stop banda/VWAP | 1,430 | 38.2 % | +0.145 | [+0.060, +0.230] | +3.45 | 13.8 |
| D · Noise solo sin stop duro | 1,366 | 41.4 % | +0.177 | [+0.055, +0.300] | +2.95 | 27.6 |
| **E · Desk (base)** | **1,392** | **40.5 %** | **+0.081** | **[+0.033, +0.129]** | **+3.55** | **8.4** |
| F · Desk sin breakeven | 1,392 | 40.6 % | +0.080 | [+0.032, +0.128] | +3.49 | 9.4 |
| G · Desk sin override | 898 | 41.1 % | +0.071 | [+0.026, +0.117] | +3.13 | 7.4 |
| H · Desk target 3R | 1,428 | 40.5 % | +0.084 | [+0.040, +0.127] | +4.06 | 7.5 |
| I · Desk target 5R | 1,400 | 40.5 % | +0.078 | [+0.033, +0.124] | +3.59 | 8.4 |
| J · Desk sin target | 1,391 | 40.5 % | +0.074 | [+0.028, +0.119] | +3.30 | 8.4 |
| K · Desk VM 1.5 | 876 | 42.4 % | +0.068 | [+0.019, +0.118] | +2.71 | 8.7 |
| L · Desk VM 0.75 | 1,730 | 38.2 % | +0.086 | [+0.035, +0.136] | +3.55 | 16.6 |

MaxDD (R) = drawdown máximo de la serie de trades, en múltiplos de R. La tabla incluye **las 12 variantes**, también las de mayor EV (B y D, +0.177 R), que no se destacan porque tienen drawdowns mucho mayores (43.1 y 27.6 R frente a 8.4 R de la base) e intervalos más anchos. Elegir una variante después de ver estos resultados es justo el sesgo de selección que el reality check intenta medir.

Reality check sobre las 12 variantes (10,000 réplicas): *p* corregido < 0.0001 con spread 0 y 1.0 (ninguna réplica igualó al estadístico observado) y 0.0009 con spread 2.5. Interpretación: **al menos una variante de la familia tiene EV positivo en esta muestra**. El test no dice cuál es la mejor: las diferencias entre E, H, I y J no son significativas (*p* entre 0.26 y 0.72).

### Hallazgos

- **El target de 10R es prácticamente decorativo.** Solo el 0.1 % de los trades de la variante E lo alcanza, y quitar el breakeven no cambia el resultado (+0.081 con BE, +0.080 sin BE).
- **Las salidas vienen del mecanismo de ruido.** En E, ~57 % de las salidas son por la banda/VWAP, ~33 % por el cierre forzoso y ~9 % por stop.
- **El filtro de la primera vela no agrega valor.** Los trades que coinciden con la primera vela rinden +0.071 R (898 trades); los de override, +0.099 R (494 trades).
- **Robustez a fricciones (variante E):**
  - Con spread de hasta 5 pts, el EV sigue positivo (+0.032 R).
  - Con retraso de 0 / 5 / 10 / 15 min: +0.081 / +0.053 / +0.082 / +0.076 R. Con 1 y 2 min el EV también queda entre +0.05 y +0.07 R. El IC 95 % queda por encima de cero en los seis retrasos (el panel muestra el valor de cada uno).
  - Si los stops se llenaran siempre en el extremo de la vela (cota pesimista): +0.069 R.
- **El ORB solo es frágil a la ejecución de stops.** Alrededor del 75 % de sus trades termina en stop; con stops llenados en el extremo, A cae de +0.138 a −0.037 R.
- **Asimetría por dirección (E):** largos +0.128 R (690 trades) contra cortos +0.035 R (702 trades). La diferencia está en el borde de lo estadísticamente significativo; no es concluyente.
- **Posible debilitamiento reciente (E):** 2023 +0.134, 2024 +0.059, 2025 +0.038, 2026 −0.046 (muestra parcial, hasta el 20 de marzo; el error estándar por año es grande).

---

## Limitaciones

- **Todo es in-sample.** El reality check corrige únicamente por las 12 variantes de este proyecto, no por la selección previa que hicieron los autores de los papers o del artículo.
- **El bootstrap remuestrea días de forma independiente.** Ignora la autocorrelación entre días (p. ej. agrupamiento de volatilidad), lo que tiende a hacer los *p* algo optimistas.
- **Precio medio y spread constante.** Los spreads reales varían (apertura, noticias, baja liquidez).
- **Resolución de 1 minuto.** El orden de los movimientos dentro de una vela es desconocido; se asume el caso conservador (stop primero). La tabla *EJECUCIÓN* del informe acota cuánto podría afectar el slippage de stops.
- **Un solo proveedor de datos** (Dukascopy vía JForex4) y un CFD, no un contrato de futuros. No se puede extrapolar a otros brokers.
- **Periodo mayormente alcista** para el NAS100.
- **Sin costos de financiamiento ni comisiones** (operativa intradía; la comisión es configurable).
- **Retraso modelado de forma simple:** retrasa el fill, no el flujo de información.
- **Referencias de precio tras días excluidos.** El "cierre de ayer" y la ventana de 14 sesiones para σ saltan los días excluidos (festivos, cierres anticipados, baja cobertura); tras un cierre anticipado, el cierre de referencia es el de la última sesión completa, no el del día previo.
- **Formatos de datos.** Solo el export de Dukascopy/JForex4 está validado con datos reales. El cargador incluye ramas para MT5 y TradingView que se probaron únicamente con archivos sintéticos (MT5 ni siquiera eso) y que usan un desfase horario fijo en el caso de MT5; no las uses sin revisar el horario.

---

## Cómo ejecutarlo

**Requisitos:** Python 3.10 o superior y las librerías de `requirements.txt`. La suite de tests pasa con pandas 2.2.3 y 3.0.x (Python 3.12 y 3.14) y el CI de GitHub Actions la ejecuta en Python 3.10 y 3.12.

```bash
pip install -r requirements.txt
```

**Datos (no incluidos en el repositorio).** Los datos del proveedor tienen restricciones de redistribución. Exporta velas de **1 minuto** de NAS100 desde JForex4 (Dukascopy) en CSV y guárdalas como:

```
data/NAS100 1m.csv
```

El cargador valida el horario con los chequeos automáticos. **Un archivo de velas de 1 hora no sirve**: la estrategia necesita la primera vela de 5 min y checks cada 30 min.

Opcional: si existe `data/NAS100 1m v2.csv` con datos posteriores, se empalma automáticamente y alimenta el test ciego.

**Ejecutar:**

```bash
python noise_desk_backtest.py        # en Windows: py noise_desk_backtest.py
```

**Configuración:** constantes al inicio del script (parámetros de la estrategia, escenarios de spread, fechas de la muestra, definición de las 12 variantes). Variables de entorno opcionales: `NOISEDESK_BASE_PATH` (carpeta de datos) y `NOISEDESK_OUTPUT_DIR` (carpeta de salida).

**Salidas** (CSV en la carpeta de datos): `NOISEDESK_NAS100_v1_trades.csv`, `_summary.csv`, `_yearly.csv`, `_sensitivity.csv`, `_delay.csv` y, si hay datos posteriores, `_forward.csv`.

---

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest                                   # 155 tests, ~10 s, sin datos reales
python -m pytest --cov=noise_desk_backtest         # cobertura de líneas (~95 %)
python tools/mutation_check.py                     # prueba de mutación (ver abajo)
```

Los tests usan velas **sintéticas** (random walk, sin ningún edge) y sesiones fabricadas a mano: verifican la *mecánica* (reglas de ejecución, costos, horarios, calendario, estadística, ausencia de lookahead, separación del test ciego), **no** la rentabilidad.

| Archivo | Qué cubre |
|---|---|
| `test_engine.py` | Ejecución trade a trade: stop antes que target, gaps, breakeven, spread bid/ask, retraso, salida por ruido, cierre forzoso, slippage |
| `test_strategy.py` | Lógica de la estrategia: agree/override, filtro de costos, ORB, reentradas, bandas con gaps |
| `test_sessions.py` | Sesiones, VWAP, σ de ruido, filtros de calendario y cobertura |
| `test_data_loader.py` | Formatos de archivo, conversión EET→UTC (incluidas las semanas de desfase de DST), empalme v2 |
| `test_stats.py` | Drawdown, IC, reality check (tasa de falsos positivos y potencia), sizing |
| `test_calendar_config.py` | Festivos NYSE 2020–2026, validación de configuración, guardias de zona horaria |
| `test_pipeline.py` | Invariantes sobre todos los trades, **causalidad**, `main()` de punta a punta, contrato de columnas de los CSV |

**Prueba de mutación.** `tools/mutation_check.py` introduce 14 bugs a propósito, uno por vez, en una copia del script (p. ej. quitar medio spread al target, hacer que σ incluya el día actual, usar la zona horaria equivocada) y comprueba que la suite falla en cada caso. Un test que no puede fallar no prueba nada; esta es la comprobación de que estos sí.

---

## Panel de resultados

`dashboard/` contiene un visor web (React + Vite) de los CSV que produce el backtest: resumen por variante, sensibilidad al spread, retraso, resultados por año y, cuando exista, el test ciego. No recalcula nada y lee los archivos en el navegador (no se suben a ningún servidor). Al abrirlo muestra **datos de ejemplo** sobre velas sintéticas, marcados como tales; elige tus CSV (`*_summary.csv`, `_sensitivity`, `_delay`, `_yearly`, `_forward`) para verlos.

```bash
cd dashboard
npm install
npm run dev      # abre la dirección que imprime (por defecto http://localhost:5173)
npm test         # lectura y formato de datos, y render básico (Vitest)
```

---

## Estructura

```
.
├── noise_desk_backtest.py   # carga de datos, sesiones, motor, estadística y reportes
├── tests/                   # suite pytest (datos sintéticos)
├── tools/mutation_check.py  # prueba de mutación reproducible
├── tools/make_demo_data.py  # regenera los CSV de ejemplo del panel
├── dashboard/               # panel web (React + Vite) con sus propios tests
├── .github/workflows/       # CI: pytest (Python 3.10 y 3.12) y panel (tests + build)
├── pytest.ini
├── requirements.txt
├── requirements-dev.txt
├── README.md
└── data/                    # no se versiona (datos del proveedor)
```

Módulos internos del script: (1) carga de datos, (2) utilidades de tiempo y chequeos de horario, (3) calendario NYSE y sesiones, (4) ejecución con spread y motor de la estrategia, (5) sizing y estadística, (6) reportes.

---

## Desarrollo asistido por IA

Este proyecto se desarrolló con asistencia de Claude (Anthropic). El motor, los reportes, los tests y el panel web se escribieron con asistencia de IA a partir de mis especificaciones; la estructura de evaluación se basa en la de mi backtest anterior (NAS100 v2). Ejecuté el backtest con mis datos, revisé los resultados y tomé las decisiones de evaluación (variantes, reglas del test ciego, qué se reporta y qué no). La corrección del motor se comprueba con el autotest, la suite de `pytest` y la prueba de mutación, que cualquiera puede reproducir con los comandos de la sección *Tests*.

---

## Referencias

- Green Giraff3, *"Every Prompt: Claude's $10 Day-Trading Desk"*, Nightly Tea. Fuente de la estrategia «Noise Desk» y de sus reglas operativas.
- Zarattini, C. & Aziz, A. (2023). *"Can Day Trading Really Be Profitable?"* SSRN 4416622. Opening Range Breakout de 5 minutos sobre QQQ/TQQQ.
- Zarattini, C., Aziz, A. & Barbon, A. (2024). *"Beat the Market: An Effective Intraday Momentum Strategy for S&P500 ETF (SPY)"*. Swiss Finance Institute Research Paper N° 24-97. SSRN 4824172. (Noise area / intraday momentum.)

---

## Aviso

Proyecto con fines educativos y de investigación. **No constituye asesoría financiera.** Operar CFDs conlleva un riesgo sustancial de pérdida, y un backtest, por riguroso que sea, no garantiza resultados futuros.

## Licencia

MIT. Ver [LICENSE](LICENSE).
