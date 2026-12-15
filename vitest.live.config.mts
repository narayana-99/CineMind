import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vitest/config";

const rootDir = path.dirname(fileURLToPath(import.meta.url));

export default defineConfig({
  test: {
    environment: "node",
    globals: true,
    include: ["tests/supabase/live-rls.integration.ts"],
    testTimeout: 20_000,
  },
  resolve: {
    alias: {
      "@": rootDir,
    },
  },
});
