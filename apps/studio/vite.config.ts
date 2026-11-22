import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In Docker the API is reachable as http://api:8000; the browser always talks to /api.
const apiTarget = process.env.STUDIO_API_PROXY || "http://localhost:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    host: "0.0.0.0",
    port: 5173,
    watch: { usePolling: true, interval: 300 },
    proxy: {
      "/api": { target: apiTarget, changeOrigin: true, ws: true, rewrite: (path) => path.replace(/^\/api/, "") },
    },
  },
  build: { chunkSizeWarningLimit: 2000 },
});
