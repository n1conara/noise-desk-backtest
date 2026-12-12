# Panel de resultados (Noise Desk)

Visor web de los CSV que produce `noise_desk_backtest.py`. No ejecuta el backtest ni recalcula nada: solo lee y muestra
`*_summary.csv`, `_sensitivity`, `_delay`, `_yearly` y `_forward`. Los archivos se leen en el navegador; nada se sube a ningún servidor.

```bash
cd dashboard
npm install
npm run dev      # http://localhost:5173
npm test         # tests de lectura/formato de datos y render básico
npm run build    # compila a dist/
```

Al abrirlo carga **datos de ejemplo** (`public/demo/`, generados con `tools/make_demo_data.py` sobre velas sintéticas sin edge).
Arrastra tus propios CSV para verlos. El CSV `summary` llama `vid` a la variante y los demás `variant`: `src/lib/data.js` lo unifica.
Stack: React + Vite, Recharts, Papa Parse, Vitest. Desarrollado con asistencia de IA.
