import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development the API is proxied, so the app is same-origin and needs no CORS setup.
// In production, nginx does the same (see frontend/nginx.conf), or set VITE_API_BASE.
const target = process.env.VITE_PROXY_TARGET || "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/v1": { target, ws: true }, // ws: the /v1/stream WebSocket
      "/health": target,
      "/docs": target,
      "/openapi.json": target,
    },
  },
  // Fonts stay files: the production CSP allows them from this site only, not as data: URLs.
  build: { assetsInlineLimit: 0 },
  test: {
    environment: "node",
    include: ["src/**/*.test.js"],
  },
});
