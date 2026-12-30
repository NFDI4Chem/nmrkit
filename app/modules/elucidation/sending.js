// Choosing and sending the spectra of a sample, for the page and for the box in the chat. They set SAMPLES (the address) and done(answer).
const $ = id => document.getElementById(id);
const KEEP = /(^|\/)(acqus|acqu2s|fid|ser|nuslist|pdata\/\d+\/(procs|proc2s|1r|1i|2rr|2ri|2ir|2ii))$/;
function say(text, bad = false) { $("say").textContent = text; $("say").className = bad ? "bad" : ""; }
function busy(on) { for (const id of ["zip", "folder"]) $(id).disabled = on; $("bar").hidden = !on; if (on) $("bar").removeAttribute("value"); }

const TABLE = Uint32Array.from({length: 256}, (_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? 0xEDB88320 ^ (n >>> 1) : n >>> 1; return n >>> 0; });
function crc(bytes) { let c = 0xFFFFFFFF; for (let i = 0; i < bytes.length; i++) c = TABLE[(c ^ bytes[i]) & 255] ^ (c >>> 8); return (c ^ 0xFFFFFFFF) >>> 0; }

// a zip file without compression, made of the files that are needed
async function zipOf(files) {
  const parts = [], list = []; let at = 0;
  for (const file of files) {
    const name = new TextEncoder().encode(file.webkitRelativePath || file.name), sum = crc(new Uint8Array(await file.arrayBuffer()));
    const head = new DataView(new ArrayBuffer(30));
    [[0, 0x04034b50], [14, sum], [18, file.size], [22, file.size]].forEach(([p, v]) => head.setUint32(p, v, true));
    [[4, 20], [6, 0x800], [12, 33], [26, name.length]].forEach(([p, v]) => head.setUint16(p, v, true));
    const entry = new DataView(new ArrayBuffer(46));
    [[0, 0x02014b50], [16, sum], [20, file.size], [24, file.size], [42, at]].forEach(([p, v]) => entry.setUint32(p, v, true));
    [[4, 20], [6, 20], [8, 0x800], [14, 33], [28, name.length]].forEach(([p, v]) => entry.setUint16(p, v, true));
    parts.push(head, name, file); list.push(entry, name); at += 30 + name.length + file.size;
  }
  const size = list.reduce((n, p) => n + p.byteLength, 0), end = new DataView(new ArrayBuffer(22));
  [[0, 0x06054b50], [12, size], [16, at]].forEach(([p, v]) => end.setUint32(p, v, true));
  [[8, files.length], [10, files.length]].forEach(([p, v]) => end.setUint16(p, v, true));
  return new Blob([...parts, ...list, end]);
}

function send(blob) {
  if (blob.size > {{megabytes}} * 1048576) { busy(false); return say("This is too large. At most {{megabytes}} MB can be sent.", true); }
  const request = new XMLHttpRequest();
  request.open("POST", SAMPLES); request.setRequestHeader("Content-Type", "application/zip"); request.responseType = "json";
  request.upload.onprogress = e => { if (e.lengthComputable) $("bar").value = e.loaded / e.total; };
  request.upload.onload = () => { $("bar").removeAttribute("value"); say("Checking the spectra…"); };
  request.onerror = () => { busy(false); say("The upload failed. Check your connection and try again.", true); };
  request.onload = () => {
    busy(false);
    const answer = request.response;
    if (request.status !== 201 || !answer) return say(answer?.problem || "The upload failed. Please try again.", true);
    say(""); done(answer);
  };
  say("Sending…"); request.send(blob);
}

async function take(files) {
  if (!files.length) return;
  busy(true); $("result").hidden = true;
  if (files.length === 1 && /\.zip$/i.test(files[0].name)) return send(files[0]);
  const needed = files.filter(f => KEEP.test(f.webkitRelativePath || f.name));
  if (!needed.length) { busy(false); return say("There are no Bruker spectra in this folder.", true); }
  say("Reading the folder…");
  try { send(await zipOf(needed)); } catch { busy(false); say("The folder could not be read.", true); }
}

const found = answer => "Found: " + answer.spectra.join(", ") + "." + (answer.unprocessed.length ? " Could not be processed, so they are not used: " + answer.unprocessed.join(", ") + ". If you can, process them in TopSpin and upload again." : "") + (answer.missing.length ? " Not found: " + answer.missing.join(", ") + ". Without them the structure may stay open." : "");

async function remove(code) {
  try {
    const answer = await fetch(SAMPLES + "/" + code, {method: "DELETE"});
    if (!answer.ok && answer.status !== 404) throw 0;
    $("result").hidden = true; say("The spectra are deleted.");
  } catch { say("Deleting failed. Please try again.", true); }
}

$("zip").onclick = () => $("zipFile").click();
$("folder").onclick = () => $("folderFiles").click();
for (const id of ["zipFile", "folderFiles"]) $(id).onchange = e => { take([...e.target.files]); e.target.value = ""; };
if (!("webkitdirectory" in $("folderFiles")) || matchMedia("(pointer: coarse)").matches) $("folder").hidden = true;
const drop = $("drop");
drop.ondragover = e => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = e => {
  e.preventDefault(); drop.classList.remove("over");
  const files = [...e.dataTransfer.files];
  if (files.length === 1 && /\.zip$/i.test(files[0].name)) take(files); else say("Only a zip file can be dropped here. For a folder, use the button.", true);
};
