import { RATE } from "./audio.mjs";
import { muxOpus } from "./opus.mjs";

const candidates = [
  { codec: "opus", opus: { frameDuration: 20000 } },
  { codec: "mp4a.40.2", aac: { format: "adts" } },
  { codec: "mp3" },
];

export async function exportOptions({ AudioEncoder, AudioData } = globalThis) {
  const formats = new Map();
  if (!AudioEncoder?.isConfigSupported || !AudioData) {
    return { formats, warning: "WebCodecs audio encoding is unavailable." };
  }

  for (const candidate of candidates) {
    const config = { ...candidate, sampleRate: RATE, numberOfChannels: 2, bitrate: 192000 };
    try {
      const result = await AudioEncoder.isConfigSupported(config);
      if (!result.supported) continue;
      if (config.codec === "opus") {
        formats.set("webm", { label: "WebM (Opus)", config });
        formats.set("mp4", { label: "MP4 (Opus)", config });
      } else if (result.config.aac?.format === "adts") {
        formats.set("aac", { label: "AAC", config });
      } else if (config.codec === "mp3") {
        formats.set("mp3", { label: "MP3", config });
      }
    } catch {
      // A browser can reject one codec while supporting others.
    }
  }
  return { formats, warning: formats.size ? "" : "No supported audio encoder was found." };
}

// The input is always audio.mjs's 44-byte header followed by interleaved s16
// stereo PCM. Feed blocks directly to WebCodecs without playing the track.
export async function encode(wav, extension, config, signal, progress) {
  const frames = (wav.size - 44) / 4;
  const packets = [];
  let description, failure, resume;
  const encoder = new AudioEncoder({
    output(chunk, metadata) {
      const packet = new Uint8Array(chunk.byteLength);
      chunk.copyTo(packet);
      packets.push(packet);
      description ??= metadata?.decoderConfig?.description;
    },
    error(error) {
      failure = error;
      resume?.();
    },
  });
  const close = () => {
    if (encoder.state !== "closed") encoder.close();
    resume?.();
  };
  signal.addEventListener("abort", close, { once: true });
  encoder.ondequeue = () => resume?.();
  try {
    signal.throwIfAborted();
    encoder.configure(config);
    // Flush the Opus lookahead and resampler. The muxer trims excess samples.
    const total = frames + (config.codec === "opus" ? RATE * 0.04 : 0);
    const block = RATE / 5;
    for (let start = 0; start < total; start += block) {
      const count = Math.min(block, total - start);
      const pcm = new Uint8Array(count * 4);
      const offset = 44 + start * 4;
      pcm.set(new Uint8Array(await wav.slice(offset, offset + pcm.length).arrayBuffer()));
      // Bound the native queue on long recordings without flushing mid-stream.
      while (encoder.encodeQueueSize >= 8 && !failure && !signal.aborted) {
        await new Promise(resolve => { resume = resolve; });
        resume = null;
      }
      signal.throwIfAborted();
      if (failure) throw failure;
      const data = new AudioData({
        format: "s16", sampleRate: RATE, numberOfChannels: 2, numberOfFrames: count,
        timestamp: Math.round(start * 1e6 / RATE), data: pcm,
      });
      try {
        encoder.encode(data);
      } finally {
        data.close();
      }
      progress(Math.min(99, Math.floor((start + count) * 100 / total)));
    }
    await encoder.flush();
    signal.throwIfAborted();
    if (!packets.length) throw new Error("No audio packets returned.");
    if (config.codec === "opus") return muxOpus(extension, packets, description, frames, RATE);
    return new Blob(packets, { type: extension === "aac" ? "audio/aac" : "audio/mpeg" });
  } finally {
    signal.removeEventListener("abort", close);
    close();
  }
}
