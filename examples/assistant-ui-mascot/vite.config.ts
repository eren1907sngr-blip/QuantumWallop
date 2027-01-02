import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The page calls /api on its own origin and this proxy forwards it to a QuantumWallop server,
// so the browser needs no CORS and the optional API key never reaches it.
const target = process.env.QUANTUMWALLOP_URL ?? "https://app.quantumwallop.atmaca.company";
const key = process.env.QUANTUMWALLOP_API_KEY;
const proxy = {
  "/api": { target, changeOrigin: true, ...(key && { headers: { "X-API-Key": key } }) },
};

// Relative asset paths let the build be served from any folder, such as /mascot/ on the QuantumWallop server.
export default defineConfig({ base: "./", plugins: [react()], server: { proxy }, preview: { proxy } });
