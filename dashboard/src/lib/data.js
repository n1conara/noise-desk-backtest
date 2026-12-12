import Papa from 'papaparse'

export const BASE = 'E' // variante base del backtest (Desk completo)
export const KINDS = ['summary', 'yearly', 'sensitivity', 'delay', 'forward']

// 'NOISEDESK_NAS100_v1_summary.csv' -> 'summary' (también acepta 'summary.csv')
export const kindOf = (name) =>
  KINDS.find((k) => name.toLowerCase().endsWith(`_${k}.csv`) || name.toLowerCase() === `${k}.csv`)

export const parseCsv = (text) =>
  Papa.parse(text.trim(), { header: true, dynamicTyping: true, skipEmptyLines: true }).data

// El CSV `summary` llama `vid` a la variante; los demás `variant`. Aquí se unifica.
export const normalizeSummary = (rows) => rows.map((r) => ({ ...r, variant: r.vid ?? r.variant }))

const isNum = (v) => typeof v === 'number' && Number.isFinite(v)
export const fix = (v, d = 2) => (isNum(v) ? v.toFixed(d) : '–') // 'inf' o vacío -> '–'
export const pct = (v) => (isNum(v) ? `${(v * 100).toFixed(1)} %` : '–')
export const fmtR = (v) => (isNum(v) ? `${v > 0 ? '+' : ''}${v.toFixed(3)}` : '–')

export const spreads = (rows) => [...new Set(rows.map((r) => r.spread))].sort((a, b) => a - b)
export const yearCols = (rows) => (rows[0] ? Object.keys(rows[0]).filter((k) => /^\d{4}$/.test(k)) : [])
