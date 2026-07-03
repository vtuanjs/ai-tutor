import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

// Backend runs separately (`just dev`, langgraph dev, which mounts the
// FastAPI app). The dev server proxies API calls there so the app can be
// built as if it's served from the same origin, matching production (FastAPI
// serves `web/dist` directly, no proxy needed). Backend URL comes from
// VITE_API_URL (web/.env.development), loaded here via Vite's loadEnv since
// this file runs in Node, not the browser (see src/config.js for the
// browser-side equivalent).
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const apiUrl = env.VITE_API_URL || "http://localhost:2024";

  return {
    plugins: [react()],
    build: {
      outDir: "dist",
    },
    server: {
      proxy: {
        "/health": apiUrl,
        "/tutor": apiUrl,
      },
    },
  };
});
