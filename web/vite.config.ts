import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The built page goes inside the Python package so `solo app` can serve it.
export default defineConfig({
  plugins: [react()],
  build: { outDir: "../solo/app/web", emptyOutDir: true, chunkSizeWarningLimit: 2500 },
  server: { proxy: { "/api": "http://127.0.0.1:8765" } },
});
