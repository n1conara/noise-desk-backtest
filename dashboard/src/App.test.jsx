import { describe, it, expect } from 'vitest'
import { renderToString } from 'react-dom/server'
import App from './App.jsx'

describe('App', () => {
  it('renderiza el título y los avisos sin datos cargados', () => {
    const html = renderToString(<App />)
    expect(html).toContain('Panel de resultados')
    expect(html).toContain('in-sample')
    expect(html).toContain('No hay datos de')
  })
})
