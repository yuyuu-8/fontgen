// Копирует WASM-файлы onnxruntime-web в public/ort, чтобы сайт не зависел от внешних CDN.
import { copyFileSync, mkdirSync } from "node:fs";
const src = "node_modules/onnxruntime-web/dist/";
mkdirSync("public/ort", { recursive: true });
for (const f of ["ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]) copyFileSync(src + f, "public/ort/" + f);
console.log("onnxruntime-web: файлы скопированы в public/ort");
