import { useEffect, useMemo, useState } from 'react'
import { LineChart, Line, BarChart, Bar, XAxis, YAxis, Tooltip, Legend, ReferenceLine, ErrorBar, ResponsiveContainer, CartesianGrid } from 'recharts'
import { BASE, KINDS, kindOf, parseCsv, normalizeSummary, fix, pct, fmtR, spreads, yearCols } from './lib/data.js'

const TABS = ['Resumen', 'Spread', 'Retraso', 'Por año', 'Test ciego']
const read = (rows, kind) => (kind === 'summary' ? normalizeSummary(rows) : rows)
// 11 colores para las demás variantes (ninguno rojo): E, la base, va en rojo grueso y dibujada encima.
const PALETTE = ['#60a5fa', '#f59e0b', '#34d399', '#a78bfa', '#f472b6', '#22d3ee', '#fb923c', '#84cc16', '#c084fc', '#38bdf8', '#e879f9']

// Tabla genérica: cols = [{ h: encabezado, f: fila => contenido }]
function Tabla({ rows, cols }) {
  return (
    <div className="table-wrap">
      <table>
        <thead><tr>{cols.map((c) => <th key={c.h}>{c.h}</th>)}</tr></thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.variant} className={r.variant === BASE ? 'base' : ''}>
              {cols.map((c) => <td key={c.h}>{c.f(r)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

const evCell = (r) => <span className={r.ev > 0 ? 'pos' : 'neg'}>{fmtR(r.ev)}</span>
const ic = (r) => `[${fmtR(r.ci_lo)}, ${fmtR(r.ci_hi)}]`

function Chart({ children }) {
  return <ResponsiveContainer width="100%" height={340}>{children}</ResponsiveContainer>
}

export default function App() {
  const [data, setData] = useState({})
  const [source, setSource] = useState('')
  const [tab, setTab] = useState(0)
  const [spread, setSpread] = useState(1)
  const [variant, setVariant] = useState(BASE)

  const ingest = (d, src) => {
    setData(d); setSource(src)
    const sp = spreads(d.summary ?? d.forward ?? [])
    setSpread(sp.includes(1) ? 1 : sp[0] ?? 0)
  }

  // Al abrir: carga los CSV de ejemplo (datos sintéticos, ver tools/make_demo_data.py)
  useEffect(() => {
    Promise.all(KINDS.map((k) =>
      fetch(`${import.meta.env.BASE_URL}demo/${k}.csv`).then((r) => r.text()).then((t) => [k, read(parseCsv(t), k)])
    )).then((e) => ingest(Object.fromEntries(e), 'demo'))
  }, [])

  // Archivos del usuario: se leen en el navegador, nada se sube a ningún servidor
  const onFiles = async (files) => {
    const d = {}
    for (const f of files) { const k = kindOf(f.name); if (k) d[k] = read(parseCsv(await f.text()), k) }
    if (Object.keys(d).length) ingest(d, 'real')
  }

  const at = (rows = []) => rows.filter((r) => r.spread === spread)
  const summary = at(data.summary)
  const sens = data.sensitivity ?? []
  const variants = [...new Set(sens.map((r) => r.variant))]
  const pivot = useMemo(() => {
    const m = new Map()
    sens.forEach((r) => m.set(r.spread, { ...(m.get(r.spread) ?? { spread: r.spread }), [r.variant]: r.ev }))
    return [...m.values()].sort((a, b) => a.spread - b.spread)
  }, [sens])
  const delay = (data.delay ?? []).map((r) => ({ ...r, err: [r.ev - r.ci_lo, r.ci_hi - r.ev] }))
  const yearly = at(data.yearly).find((r) => r.variant === variant)
  const years = yearCols(data.yearly ?? []).map((y) => ({ year: y, ev: yearly?.[y] }))
  const forward = at(data.forward)

  const Falta = ({ k }) => <p>No hay datos de «{k}». Arrastra el archivo <code>*_{k}.csv</code>.</p>
  const SpreadSel = (
    <label>Spread: <select value={spread} onChange={(e) => setSpread(Number(e.target.value))}>
      {spreads(data.summary ?? data.forward ?? data.yearly ?? []).map((s) => <option key={s}>{s}</option>)}
    </select> pts</label>
  )

  return (
    <main onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); onFiles(e.dataTransfer.files) }}>
      <h1>Noise Desk · Panel de resultados</h1>
      {source === 'demo' && <div className="banner"><b>DATOS DE EJEMPLO:</b> velas sintéticas sin ningún edge. No son resultados de la estrategia.</div>}
      <div className="banner">Los resultados de las primeras cuatro pestañas son <b>in-sample</b>: no son evidencia de rentabilidad futura.</div>
      <div className="drop">
        Elige con el botón (o arrastra a cualquier parte de la página) los CSV de salida del backtest (<code>*_summary.csv</code>, <code>_sensitivity</code>, <code>_delay</code>, <code>_yearly</code>, <code>_forward</code>) o{' '}
        <input type="file" multiple accept=".csv" onChange={(e) => onFiles(e.target.files)} />. Se leen en tu navegador.
      </div>
      <nav className="tabs">{TABS.map((t, i) => <button key={t} className={i === tab ? 'on' : ''} onClick={() => setTab(i)}>{t}</button>)}</nav>
      <section>
        {tab === 0 && (data.summary ? <>{SpreadSel}<Tabla rows={summary} cols={[
          { h: 'Variante', f: (r) => `${r.variant} · ${r.name}` }, { h: 'Trades', f: (r) => r.n }, { h: 'Win rate', f: (r) => pct(r.wr) },
          { h: 'EV (R)', f: evCell }, { h: 'IC 95 %', f: ic }, { h: 'PF', f: (r) => fix(r.pf) },
          { h: 't(día)', f: (r) => fix(r.t_day) }, { h: 'MaxDD (R)', f: (r) => fix(r.maxdd_r, 1) }]} /></> : <Falta k="summary" />)}
        {tab === 1 && (pivot.length ? <><p>EV por trade (R) según el spread. La variante base ({BASE}) es la línea roja gruesa.</p><Chart>
          <LineChart data={pivot}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="spread" /><YAxis /><Tooltip formatter={(v) => fmtR(v)} /><Legend />
            <ReferenceLine y={0} stroke="#888" />
            {variants.filter((v) => v !== BASE).map((v, i) => <Line key={v} dataKey={v} dot={false} stroke={PALETTE[i % PALETTE.length]} strokeWidth={1.5} strokeOpacity={0.7} />)}
            {variants.includes(BASE) && <Line dataKey={BASE} stroke="#ef4444" strokeWidth={4} dot={{ r: 3 }} />}
          </LineChart></Chart></> : <Falta k="sensitivity" />)}
        {tab === 2 && (delay.length ? <><p>EV de la variante base según los minutos de retraso (barras = IC 95 %).</p><Chart>
          <BarChart data={delay}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="delay_min" unit=" min" /><YAxis /><Tooltip formatter={(v) => (isFinite(v) ? fmtR(v) : v)} /><ReferenceLine y={0} stroke="#888" />
            <Bar dataKey="ev" fill="#2563eb"><ErrorBar dataKey="err" stroke="#888" /></Bar></BarChart></Chart></> : <Falta k="delay" />)}
        {tab === 3 && (data.yearly ? <>{SpreadSel}{' '}<label>Variante: <select value={variant} onChange={(e) => setVariant(e.target.value)}>
          {variants.map((v) => <option key={v}>{v}</option>)}</select></label>
          <Chart><BarChart data={years}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="year" /><YAxis /><Tooltip formatter={(v) => fmtR(v)} /><ReferenceLine y={0} stroke="#888" />
            <Bar dataKey="ev" fill="#2563eb" /></BarChart></Chart></> : <Falta k="yearly" />)}
        {tab === 4 && (forward.length ? <><div className="banner"><b>Fuera de muestra.</b> Solo muestra los resultados del test ciego; no aplica ninguna regla de decisión.</div>{SpreadSel}<Tabla rows={forward} cols={[
          { h: 'Variante', f: (r) => r.variant }, { h: 'Trades', f: (r) => r.n }, { h: 'Win rate', f: (r) => pct(r.wr) }, { h: 'EV (R)', f: evCell }, { h: 'IC 95 %', f: ic }]} /></> : <Falta k="forward" />)}
      </section>
    </main>
  )
}
