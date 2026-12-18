import { FRAMES, BINS } from "./audio.mjs";

async function open(model, adapter) {
  const ort = adapter
    ? await import("./vendor/ort.webgpu.min.mjs")
    : await import("./vendor/ort.wasm.min.mjs");
  ort.env.wasm.wasmPaths = new URL("./vendor/", import.meta.url).href;
  ort.env.wasm.numThreads = globalThis.crossOriginIsolated
    ? Math.min(4, Math.max(1, Math.floor(navigator.hardwareConcurrency / 2) || 1))
    : 1;
  if (adapter) ort.env.webgpu.adapter = adapter;
  const session = await ort.InferenceSession.create(model, {
    executionProviders: [adapter ? "webgpu" : "wasm"],
  });
  return {
    backend: adapter ? "WebGPU" : "WASM",
    release: () => session.release(),
    async run(data) {
      const magnitude = new ort.Tensor("float32", data, [1, FRAMES, BINS, 2]);
      const { vocals, accompaniment } = await session.run({ magnitude });
      return { vocals: vocals.data, accompaniment: accompaniment.data };
    },
  };
}

export async function requestAdapter() {
  try {
    return await globalThis.navigator?.gpu?.requestAdapter() ?? null;
  } catch {
    return null;
  }
}

export async function createEngine(model, onFallback, adapter = requestAdapter()) {
  let engine;
  try {
    const gpu = await adapter;
    if (gpu) engine = await open(model, gpu);
  } catch (error) {
    console.warn("WebGPU initialization failed. Using WASM.", error);
  }
  if (!engine) return open(model);

  // Some drivers only fail when compiling or executing the first real input.
  // Retry the same block without dropping audio or redoing previous blocks.
  return {
    get backend() { return engine.backend; },
    release: () => engine.release(),
    async run(data) {
      if (engine.backend === "WASM") return engine.run(data);
      try {
        const masks = await engine.run(data);
        // A lost device may return zeroed buffers instead of rejecting run().
        // Spleeter's two ratio masks should add up to one, even in silence.
        for (let i = 0; i < data.length; i += 1021) {
          const sum = masks.vocals[i] + masks.accompaniment[i];
          if (!(Math.abs(sum - 1) < 0.001)) throw new Error("Invalid WebGPU output");
        }
        return masks;
      } catch (error) {
        console.warn("WebGPU inference failed. Retrying with WASM.", error);
        await engine.release().catch(() => {});
        engine = await open(model);
        model = null;
        onFallback?.();
        return engine.run(data);
      }
    },
  };
}
