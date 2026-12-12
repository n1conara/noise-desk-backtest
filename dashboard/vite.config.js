import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// base './' permite publicar en GitHub Pages (subcarpeta) sin rutas rotas.
export default defineConfig({ base: './', plugins: [react()], test: { environment: 'node' } })
