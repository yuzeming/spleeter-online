// Minimal single-track containers for the stereo 20 ms Opus packets produced
// by AudioEncoder. Opus timestamps and pre-skip are always in 48 kHz samples.
const RATE = 48000;
const FRAME = 960;
const text = new TextEncoder();
const ascii = value => text.encode(value);
const u8 = value => Uint8Array.of(value);
const u16 = value => Uint8Array.of(value >>> 8, value);
const u32 = value => Uint8Array.of(value >>> 24, value >>> 16, value >>> 8, value);
function f64(value) {
  const bytes = new Uint8Array(8);
  new DataView(bytes.buffer).setFloat64(0, value);
  return bytes;
}

function join(parts) {
  const result = new Uint8Array(parts.reduce((size, part) => size + part.length, 0));
  let offset = 0;
  for (const part of parts) {
    result.set(part, offset);
    offset += part.length;
  }
  return result;
}

export function muxOpus(extension, packets, description, frames, inputRate) {
  const head = new Uint8Array(description);
  if (head.length !== 19 || new TextDecoder().decode(head.subarray(0, 8)) !== "OpusHead" ||
      head[9] !== 2 || head[18] !== 0) {
    throw new Error("Missing or unsupported Opus configuration.");
  }
  const skip = new DataView(head.buffer).getUint16(10, true);
  const length = Math.round(frames * RATE / inputRate);
  // Keep a second packet for MP4 readers that discard a single priming packet.
  const count = Math.max(extension === "mp4" ? 2 : 1, Math.ceil((length + skip) / FRAME));
  if (packets.length < count) throw new Error("Incomplete Opus stream.");
  packets.length = count;
  if (extension === "webm") return webm(packets, head, length, skip);
  return mp4(packets, head, length, skip);
}

// EBML element with a minimally sized ID and variable-length payload size.
function element(id, ...parts) {
  const tag = u32(id).subarray(Math.clz32(id) >> 3);
  const size = parts.reduce((n, part) => n + part.length, 0);
  const sizeBytes = size < 127 ? u8(0x80 | size)
    : size < 16383 ? u16(0x4000 | size) : u32(0x10000000 | size);
  return join([tag, sizeBytes, ...parts]);
}

function webm(packets, head, length, skip) {
  const header = element(0x1a45dfa3,
    element(0x4282, ascii("webm")), element(0x4287, u8(4)), element(0x4285, u8(2)));
  const info = element(0x1549a966,
    element(0x2ad7b1, u32(1000000)), // millisecond timebase
    element(0x4489, f64(length / 48)),
    element(0x4d80, ascii("Spleeter")), element(0x5741, ascii("Spleeter")));
  const tracks = element(0x1654ae6b, element(0xae,
    element(0xd7, u8(1)), element(0x73c5, u8(1)), element(0x83, u8(2)),
    element(0x86, ascii("A_OPUS")), element(0x63a2, head),
    element(0x56aa, u32(Math.round(skip * 1e9 / RATE))), // CodecDelay
    element(0x56bb, u32(80000000)), // SeekPreRoll
    element(0xe1, element(0xb5, f64(RATE)), element(0x9f, u8(2)))));

  const clusters = [];
  const padding = packets.length * FRAME - skip - length;
  // Five-second clusters keep block offsets within signed 16-bit timecodes.
  for (let start = 0; start < packets.length; start += 250) {
    const blocks = [element(0xe7, u32(start * 20))];
    for (let i = start; i < Math.min(start + 250, packets.length); i++) {
      const offset = u16((i - start) * 20);
      if (padding && i === packets.length - 1) {
        blocks.push(element(0xa0, element(0xa1, u8(0x81), offset, u8(0), packets[i]),
          element(0x75a2, u32(Math.round(padding * 1e9 / RATE))))); // DiscardPadding
      } else {
        blocks.push(element(0xa3, u8(0x81), offset, u8(0x80), packets[i]));
      }
    }
    clusters.push(element(0x1f43b675, ...blocks));
  }
  const segment = Uint8Array.of(0x18, 0x53, 0x80, 0x67, 1, 255, 255, 255, 255, 255, 255, 255);
  return new Blob([header, segment, info, tracks, ...clusters], { type: "audio/webm" });
}

function box(type, ...parts) {
  const size = parts.reduce((n, part) => n + part.length, 8);
  return join([u32(size), ascii(type), ...parts]);
}

function mp4(packets, head, length, skip) {
  // The sample table describes complete packets. The edit list selects the
  // original audio within them, excluding encoder delay and end padding.
  const ftyp = box("ftyp", ascii("isom"), u32(0), ascii("isomiso2mp41"));
  const zeros = n => new Uint8Array(n);
  const matrix = join([u32(65536), zeros(12), u32(65536), zeros(12), u32(1 << 30)]);
  const mvhd = box("mvhd", zeros(12), u32(RATE), u32(length), u32(65536),
    u16(256), zeros(10), matrix, zeros(24), u32(2));
  const tkhd = box("tkhd", u32(7), zeros(8), u32(1), zeros(4), u32(length),
    zeros(12), u16(256), zeros(2), matrix, zeros(8));
  const edts = box("edts", box("elst", u32(0), u32(1), u32(length), u32(skip), u32(65536)));
  const mdhd = box("mdhd", zeros(12), u32(RATE), u32(packets.length * FRAME), u16(0x55c4), zeros(2));
  const hdlr = box("hdlr", zeros(8), ascii("soun"), zeros(13));
  const dinf = box("dinf", box("dref", u32(0), u32(1), box("url ", u32(1))));
  // dOps stores the OpusHead fields in big-endian order.
  const view = new DataView(head.buffer);
  const dOps = box("dOps", u8(0), u8(2), u16(skip), u32(view.getUint32(12, true)),
    u16(view.getUint16(16, true)), u8(0));
  const entry = box("Opus", zeros(6), u16(1), zeros(8), u16(2), u16(16),
    zeros(4), u32(RATE * 65536), dOps);
  const count = packets.length;
  const stts = box("stts", u32(0), u32(1), u32(count), u32(FRAME));
  const stbl = box("stbl",
    box("stsd", u32(0), u32(1), entry), stts,
    box("stsc", u32(0), u32(1), u32(1), u32(count), u32(1)),
    box("stsz", zeros(8), u32(count), join(packets.map(p => u32(p.length)))),
    box("stco", u32(0), u32(1), u32(ftyp.length + 8)));
  const minf = box("minf", box("smhd", zeros(8)), dinf, stbl);
  const moov = box("moov", mvhd, box("trak", tkhd, edts, box("mdia", mdhd, hdlr, minf)));
  const size = packets.reduce((n, packet) => n + packet.length, 8);
  return new Blob([ftyp, u32(size), ascii("mdat"), ...packets, moov], { type: "audio/mp4" });
}
