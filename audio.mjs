// Spleeter's 2stems.json and EstimatorSpecBuilder use a periodic Hann window.
export const RATE = 44100;
export const FRAMES = 512;
export const BINS = 1024;
const SIZE = 4096;
const HOP = 1024;
const BLOCK = FRAMES * HOP;
const windowFn = new Float64Array(SIZE);
const reversed = new Uint16Array(SIZE);
const cos = new Float64Array(SIZE / 2);
const sin = new Float64Array(SIZE / 2);
for (let i = 0; i < SIZE; i++) {
  const phase = 2 * Math.PI * i / SIZE;
  windowFn[i] = 0.5 - 0.5 * Math.cos(phase);
  reversed[i] = (reversed[i >> 1] >> 1) | ((i & 1) * (SIZE >> 1));
  if (i < SIZE / 2) {
    cos[i] = Math.cos(phase);
    sin[i] = Math.sin(phase);
  }
}

// In-place radix-2 FFT. Inverse scaling is combined with the synthesis window.
function fft(real, imag, inverse) {
  for (let i = 0; i < SIZE; i++) {
    const j = reversed[i];
    if (j > i) {
      const re = real[i], im = imag[i];
      real[i] = real[j];
      imag[i] = imag[j];
      real[j] = re;
      imag[j] = im;
    }
  }
  for (let half = 1; half < SIZE; half *= 2) {
    const stride = SIZE / (half * 2);
    for (let start = 0; start < SIZE; start += 2 * half) {
      for (let i = start, k = 0; i < start + half; i++, k += stride) {
        const j = i + half;
        const s = inverse ? sin[k] : -sin[k];
        const re = real[j] * cos[k] - imag[j] * s;
        const im = real[j] * s + imag[j] * cos[k];
        real[j] = real[i] - re;
        imag[j] = imag[i] - im;
        real[i] += re;
        imag[i] += im;
      }
    }
  }
}

function wavHeader(length) {
  const view = new DataView(new ArrayBuffer(44));
  const tag = (offset, text) => {
    for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i));
  };
  tag(0, "RIFF");
  view.setUint32(4, 36 + length * 4, true);
  tag(8, "WAVEfmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 2, true);
  view.setUint32(24, RATE, true);
  view.setUint32(28, RATE * 4, true);
  view.setUint16(32, 4, true);
  view.setUint16(34, 16, true);
  tag(36, "data");
  view.setUint32(40, length * 4, true);
  return view;
}

// Commit only samples that no subsequent frame can change. Carry the overlap
// into the next block so even long songs need just one block of float output.
class Stem {
  constructor(length) {
    this.parts = [wavHeader(length)];
    this.length = length;
    this.channels = [new Float32Array(BLOCK + SIZE), new Float32Array(BLOCK + SIZE)];
  }

  write(offset) {
    const start = Math.max(-offset, 0);
    const end = Math.min(BLOCK, this.length - offset);
    const pcm = new DataView(new ArrayBuffer((end - start) * 4));
    for (let i = start; i < end; i++) {
      for (let ch = 0; ch < 2; ch++) {
        const x = this.channels[ch][i];
        const sample = Math.max(-32768, Math.min(32767, Math.round(x * 32768)));
        pcm.setInt16((i - start) * 4 + ch * 2, sample, true);
      }
    }
    this.parts.push(new Blob([pcm]));
    for (const channel of this.channels) {
      channel.copyWithin(0, BLOCK);
      channel.fill(0, SIZE);
    }
  }

  finish() {
    return new Blob(this.parts, { type: "audio/wav" });
  }
}

export async function separate(channels, infer, progress) {
  const length = channels[0].length;
  if (!length || 36 + length * 4 > 0xffffffff) throw new Error("Audio length is outside the supported WAV range.");
  const stems = { vocals: new Stem(length), accompaniment: new Stem(length) };
  const real = new Float64Array(SIZE), imag = new Float64Array(SIZE);
  const magnitude = new Float32Array(FRAMES * BINS * 2);
  const spectrumRe = new Float32Array(magnitude.length);
  const spectrumIm = new Float32Array(magnitude.length);
  // TensorFlow prepends one window of silence and pads the last partial frame.
  const blocks = Math.ceil((length + SIZE) / BLOCK);
  for (let block = 0; block < blocks; block++) {
    const offset = block * BLOCK - SIZE;
    const frames = Math.min(FRAMES, Math.ceil((length - offset) / HOP));
    progress(block, blocks);
    magnitude.fill(0);
    for (let t = 0; t < frames; t++) {
      const start = offset + t * HOP;
      for (let ch = 0; ch < 2; ch++) {
        const samples = channels[ch] ?? channels[0];
        for (let i = 0; i < SIZE; i++) {
          const j = start + i;
          real[i] = j >= 0 && j < length ? samples[j] * windowFn[i] : 0;
        }
        imag.fill(0);
        fft(real, imag, false);
        for (let f = 0, p = t * BINS * 2 + ch; f < BINS; f++, p += 2) {
          spectrumRe[p] = real[f];
          spectrumIm[p] = imag[f];
          magnitude[p] = Math.sqrt(real[f] * real[f] + imag[f] * imag[f]);
        }
      }
    }

    const masks = await infer(magnitude);
    for (const [name, stem] of Object.entries(stems)) {
      const mask = masks[name];
      for (let t = 0; t < frames; t++) {
        for (let ch = 0; ch < 2; ch++) {
          // Restore conjugate symmetry and leave the unmodelled high bins at zero.
          real.fill(0);
          imag.fill(0);
          const base = t * BINS * 2 + ch;
          real[0] = spectrumRe[base] * mask[base];
          for (let f = 1, p = base + 2; f < BINS; f++, p += 2) {
            real[f] = real[SIZE - f] = spectrumRe[p] * mask[p];
            imag[f] = spectrumIm[p] * mask[p];
            imag[SIZE - f] = -imag[f];
          }
          fft(real, imag, true);
          const output = stem.channels[ch];
          for (let i = 0; i < SIZE; i++) {
            output[t * HOP + i] += real[i] * windowFn[i] * (2 / (3 * SIZE));
          }
        }
      }
      stem.write(offset);
    }
  }
  return { vocals: stems.vocals.finish(), accompaniment: stems.accompaniment.finish() };
}
