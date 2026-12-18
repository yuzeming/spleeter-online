import { RATE } from "./audio.mjs";
import { encode, exportOptions } from "./encode.mjs";

const $ = selector => document.querySelector(selector);
const dropZone = $(".file");
const fileInput = $("#file");
const example = $("#example");
const convert = $("#convert");
const format = $("#format");
const players = document.querySelectorAll("audio");
const downloads = document.querySelectorAll(".export button");
let source;
let stems;
let worker;
let exportJob;

let formats = new Map();
exportOptions().then(options => {
  formats = options.formats;
  for (const [extension, { label }] of formats) {
    format.add(new Option(label, extension));
  }
  format.disabled = !formats.size;
  if (options.warning) {
    $("#format-warning span").textContent = options.warning;
    $("#format-warning").hidden = false;
  }
});

function showBackend(backend) {
  $("#backend").value = backend === "WebGPU" ? "GPU (WebGPU)"
    : backend === "WASM" ? "CPU (WASM)" : "Unavailable";
}

for (const audio of players) {
  audio.onplay = () => {
    for (const other of players) if (other !== audio) other.pause();
  };
}

function progress(label, percent, backend) {
  $("#step").textContent = label;
  $("#percent").value = Math.round(percent) + "%";
  $("progress").value = percent;
  if (backend) showBackend(backend);
}

function setSourceDisabled(disabled) {
  fileInput.disabled = example.disabled = disabled;
}

function setConverting(active) {
  setSourceDisabled(active);
  convert.hidden = active;
  $("#cancel").hidden = !active;
}

function cancel() {
  worker?.terminate();
  worker = null;
  setConverting(false);
  progress("", 0);
}

function fail(message) {
  $("#error").textContent = message;
  $("#error").hidden = false;
}

async function decode(file) {
  const context = new OfflineAudioContext(2, 1, RATE);
  let decoded = await context.decodeAudioData(await file.arrayBuffer());
  if (decoded.numberOfChannels > 2) {
    const mixer = new OfflineAudioContext(2, decoded.length, RATE);
    const node = mixer.createBufferSource();
    node.buffer = decoded;
    node.connect(mixer.destination);
    node.start();
    decoded = await mixer.startRendering();
  }
  return Array.from({ length: decoded.numberOfChannels }, (_, i) => decoded.getChannelData(i));
}

async function select(file, isExample = false) {
  if (!file || fileInput.disabled) return;
  setSourceDisabled(true);
  convert.disabled = true;
  $("#error").hidden = true;
  source = stems = null;
  stopEncoding();
  for (const audio of players) {
    if (!audio.src) continue;
    audio.pause();
    URL.revokeObjectURL(audio.src);
    audio.removeAttribute("src");
    audio.load();
  }
  progress("Reading audio", 0);
  try {
    if (file !== fileInput.files[0]) {
      const transfer = new DataTransfer();
      transfer.items.add(file);
      fileInput.files = transfer.files;
    }
    const channels = await decode(file);
    source = { file, channels, isExample };
    $("#original audio").src = URL.createObjectURL(file);
    convert.disabled = false;
  } catch {
    fileInput.value = "";
    fail("Could not read this file. Choose a supported audio file, such as MP3 or WAV.");
  } finally {
    setSourceDisabled(false);
    progress("", 0);
  }
}

function createWorker() {
  const thread = new Worker("./worker.mjs", { type: "module" });
  thread.onerror = () => {
    if (thread !== worker) return;
    cancel();
    showBackend(null);
    fail("Could not start the audio worker. Serve the page over HTTP or HTTPS.");
  };
  thread.onmessage = ({ data }) => {
    if (thread !== worker) return;
    if (data.type === "backend") showBackend(data.backend);
    if (data.type === "progress") progress(data.label, data.percent, data.backend);
    if (data.type === "error") {
      cancel();
      fail(data.message);
    }
    if (data.type === "done") {
      stems = data.stems;
      for (const [id, blob] of Object.entries(stems)) {
        $("#" + id + " audio").src = URL.createObjectURL(blob);
      }
      updateDownloads();
      setConverting(false);
      convert.disabled = true;
      progress("", 100, data.backend);
    }
  };
  return thread;
}

// Start the capability check immediately. Inference remains opt-in.
try {
  worker = createWorker();
} catch {
  showBackend(null);
  fail("This browser cannot start the audio worker.");
}

convert.onclick = async () => {
  $("#original audio").pause();
  $("#error").hidden = true;
  setConverting(true);
  progress("Preparing", 0);
  let thread;
  try {
    worker ??= createWorker();
    thread = worker;
    // Cancellation terminates the worker that owns the transferred samples.
    const channels = source.channels ?? await decode(source.file);
    if (thread !== worker) return;
    thread.postMessage(channels, channels.map(channel => channel.buffer));
    source.channels = null;
  } catch (error) {
    if (thread && thread !== worker) return;
    console.error(error);
    cancel();
    fail("Could not start conversion. Try selecting the audio file again.");
  }
};

function save(blob, filename) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 60000);
}

function updateDownloads(activeButton) {
  format.disabled = !!activeButton || !formats.size;
  for (const button of downloads) {
    const id = button.closest("section").id;
    const active = button === activeButton;
    button.disabled = !stems || (!!activeButton && !active);
    button.textContent = active ? "Cancel" : "Download";
    button.setAttribute("aria-label", active ? "Cancel " + id + " conversion" : "Download " + id);
    const status = button.parentElement.querySelector("output");
    const done = !!stems && !active;
    status.classList.toggle("done", done);
    status.value = done ? "Done" : "";
  }
}

function stopEncoding() {
  exportJob?.abort();
  exportJob = null;
  updateDownloads();
}

async function download(button) {
  const track = button.closest("section");
  const id = track.id;
  $("#error").hidden = true;
  const extension = format.value;
  const filename = source.file.name.replace(/\.[^.]+$/, "") + "_" + id + "." + extension;
  if (extension === "wav") return save(stems[id], filename);

  const { label, config } = formats.get(extension);
  const job = new AbortController();
  exportJob = job;
  updateDownloads(button);
  const status = track.querySelector("output");
  const update = percent => { status.value = percent + "%"; };
  update(0);
  try {
    const blob = await encode(stems[id], extension, config, job.signal, update);
    if (!job.signal.aborted) save(blob, filename);
  } catch (error) {
    if (!job.signal.aborted) {
      console.error(error);
      fail("Could not encode " + label + ". Try downloading WAV.");
    }
  } finally {
    if (exportJob === job) stopEncoding();
  }
}

for (const button of downloads) {
  button.onclick = () => exportJob ? stopEncoding() : download(button);
}
$("#cancel").onclick = cancel;
fileInput.onchange = () => select(fileInput.files[0]);
example.onclick = async () => {
  if (source && !source.isExample) {
    const warning = stems ? " This will clear the separated tracks." : "";
    if (!confirm("Replace “" + source.file.name + "” with the example audio?" + warning)) return;
  }
  const name = "audio_example.mp3";
  const wasDisabled = convert.disabled;
  setSourceDisabled(true);
  convert.disabled = true;
  $("#error").hidden = true;
  $("#step").textContent = "Loading example";
  let file;
  try {
    const response = await fetch(name);
    if (!response.ok) throw new Error(response.statusText);
    file = new File([await response.blob()], name, { type: "audio/mpeg" });
  } catch {
    fail("Could not load the example. Try again or choose an audio file.");
    return;
  } finally {
    setSourceDisabled(false);
    convert.disabled = wasDisabled;
    $("#step").textContent = "";
  }
  select(file, true);
};
document.ondragover = event => {
  event.preventDefault();
  if (!fileInput.disabled && event.dataTransfer.types.includes("Files")) {
    dropZone.classList.add("dragging");
  }
};
document.ondragleave = event => {
  if (!event.relatedTarget) dropZone.classList.remove("dragging");
};
document.ondrop = event => {
  event.preventDefault();
  dropZone.classList.remove("dragging");
  select(event.dataTransfer.files[0]);
};
