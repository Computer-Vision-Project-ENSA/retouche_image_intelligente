import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  // In development, the API runs beside Vite: uvicorn backend.app.main:app --port 7860
  server: {
    proxy: { '/api': 'http://localhost:7860' },
  },
})
