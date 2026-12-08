import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// BASE — путь сайта: "/" локально, "/fontgen/" на GitHub Pages
export default defineConfig({
  base: process.env.BASE || "/",
  plugins: [react()],
  server: { host: true, port: 5173 },
  preview: { host: true, port: 5173 },
});
