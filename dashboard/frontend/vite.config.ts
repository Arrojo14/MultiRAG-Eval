import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

/** The API the dev and preview servers proxy `/api` to; set DASHBOARD_API for another port. */
const API_TARGET = process.env.DASHBOARD_API ?? 'http://127.0.0.1:8000'

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': API_TARGET,
    },
  },
  preview: {
    proxy: {
      '/api': API_TARGET,
    },
  },
})
