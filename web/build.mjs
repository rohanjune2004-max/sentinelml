// Bundles src/main.tsx into dist/. Works after `npm install`, or against global
// packages with: NODE_PATH=/opt/npm-tools/node_modules node build.mjs
import { copyFile, mkdir, rm } from "node:fs/promises";
import { createRequire } from "node:module";
import { delimiter, join } from "node:path";
import { fileURLToPath } from "node:url";

// require() honours NODE_PATH; ESM `import` does not.
const { build } = createRequire(import.meta.url)("esbuild");

const root = fileURLToPath(new URL(".", import.meta.url));
const dist = join(root, "dist");

await rm(dist, { recursive: true, force: true });
await mkdir(dist, { recursive: true });

await build({
  absWorkingDir: root,
  entryPoints: ["src/main.tsx"],
  outfile: "dist/main.js",
  bundle: true,
  format: "esm",
  target: "es2022",
  jsx: "automatic",
  minify: true,
  sourcemap: true,
  define: { "process.env.NODE_ENV": '"production"' },
  nodePaths: (process.env.NODE_PATH ?? "").split(delimiter).filter(Boolean),
  logLevel: "info",
});

for (const file of ["index.html", "styles.css"]) {
  await copyFile(join(root, file), join(dist, file));
}
