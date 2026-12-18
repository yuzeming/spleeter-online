import { separate } from "./audio.mjs";
import { createEngine, requestAdapter } from "./inference.mjs";

let engine;
let percent;

// Probe in the same worker that will run ONNX. No model or runtime download yet.
const adapter = requestAdapter();
adapter.then(gpu => {
  const backend = typeof WebAssembly === "undefined" ? null : gpu ? "WebGPU" : "WASM";
  self.postMessage({ type: "backend", backend });
});

function progress(label, value = percent) {
  percent = value;
  self.postMessage({ type: "progress", label, percent, backend: engine?.backend });
}

async function loadModel() {
  progress("Loading model", 1);
  const response = await fetch("./2stems.onnx");
  if (!response.ok) throw new Error("Could not load 2stems.onnx.");
  const length = Number(response.headers.get("Content-Length"));
  if (!length || response.headers.has("Content-Encoding") || !response.body) {
    return new Uint8Array(await response.arrayBuffer());
  }
  const model = new Uint8Array(length);
  const reader = response.body.getReader();
  let offset = 0;
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    model.set(value, offset);
    offset += value.length;
    const valuePercent = 1 + Math.round(20 * offset / length);
    if (percent !== valuePercent) progress("Loading model", valuePercent);
  }
  if (offset !== length) throw new Error("Incomplete model download.");
  return model;
}

self.onmessage = async ({ data }) => {
  try {
    if (!engine) {
      const model = await loadModel();
      progress("Starting runtime", 22);
      engine = await createEngine(model, () => progress("Converting"), adapter);
    }
    const stems = await separate(data, engine.run, (index, count) => {
      progress("Converting", 25 + 74 * index / count);
    });
    self.postMessage({ type: "done", stems, backend: engine.backend });
  } catch (error) {
    console.error(error);
    self.postMessage({
      type: "error",
      message: engine
        ? "Conversion failed. Try a shorter audio file or free up memory."
        : "Could not load the model or runtime. Check the site files and try again.",
    });
  }
};
