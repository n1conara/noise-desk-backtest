import { describe, it, expect } from 'vitest'
import { readFileSync } from 'node:fs'
import { kindOf, parseCsv, normalizeSummary, fix, pct, fmtR, spreads, yearCols, KINDS } from './data.js'

const demo = (k) => parseCsv(readFileSync(`public/demo/${k}.csv`, 'utf8'))

describe('kindOf', () => {
  it('reconoce los nombres reales de salida y los del demo', () => {
    expect(kindOf('NOISEDESK_NAS100_v1_summary.csv')).toBe('summary')
    expect(kindOf('NOISEDESK_NAS100_v1_forward.csv')).toBe('forward')
    expect(kindOf('delay.csv')).toBe('delay')
  })
  it('ignora lo demás (trades, otros archivos)', () => {
    expect(kindOf('NOISEDESK_NAS100_v1_trades.csv')).toBeUndefined()
    expect(kindOf('notas.txt')).toBeUndefined()
  })
})

describe('parseCsv y formato', () => {
  it('convierte números y deja vacíos como null', () => {
    const [r] = parseCsv('variant,spread,ev,breakeven_spread\nA,1.0,-0.05,\n')
    expect(r).toEqual({ variant: 'A', spread: 1, ev: -0.05, breakeven_spread: null })
  })
  it('formatea sin romperse con null, vacío o "inf"', () => {
    expect([fix(null), fix('inf'), fix(1.2345)]).toEqual(['–', '–', '1.23'])
    expect([pct(0.4056), pct(undefined)]).toEqual(['40.6 %', '–'])
    expect([fmtR(0.0814), fmtR(-0.05), fmtR(null)]).toEqual(['+0.081', '-0.050', '–'])
  })
  it('spreads y yearCols', () => {
    expect(spreads([{ spread: 2.5 }, { spread: 0 }, { spread: 2.5 }])).toEqual([0, 2.5])
    expect(yearCols([{ variant: 'E', 2023: 1, 2024: 2, spread: 1 }])).toEqual(['2023', '2024'])
  })
})

describe('contrato con los CSV que genera el backtest (datos demo)', () => {
  it('summary: 12 variantes y la columna vid pasa a variant', () => {
    const rows = normalizeSummary(demo('summary'))
    expect(new Set(rows.map((r) => r.variant)).size).toBe(12)
    for (const c of ['n', 'wr', 'ev', 'ci_lo', 'ci_hi', 'pf', 't_day', 'maxdd_r', 'name']) expect(rows[0]).toHaveProperty(c)
  })
  it('sensitivity, delay, forward y yearly traen las columnas que usa el panel', () => {
    expect(Object.keys(demo('sensitivity')[0])).toEqual(expect.arrayContaining(['variant', 'spread', 'ev']))
    expect(Object.keys(demo('delay')[0])).toEqual(expect.arrayContaining(['delay_min', 'ev', 'ci_lo', 'ci_hi']))
    expect(Object.keys(demo('forward')[0])).toEqual(expect.arrayContaining(['variant', 'spread', 'n', 'ev']))
    expect(yearCols(demo('yearly')).length).toBeGreaterThan(0)
  })
  it('todos los tipos esperados existen', () => {
    for (const k of KINDS) expect(demo(k).length).toBeGreaterThan(0)
  })
})
