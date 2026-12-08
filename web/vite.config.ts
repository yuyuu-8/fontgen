import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// /api проксируется на FastAPI (в docker-compose адрес задаётся переменной API_URL)
export default defineConfig({
  plugins: [react()],
  server: {
    host: true,
    port: 5173,
    proxy: { "/api": process.env.API_URL || "http://localhost:8000" },
  },
  preview: { host: true, port: 5173, proxy: { "/api": process.env.API_URL || "http://localhost:8000" } },
});
