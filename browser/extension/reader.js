"use strict";

const labels = {
  en: {
    privacy: "Processed on this device", open: "Open image", source: "Screenshot", result: "Recognized text",
    empty: "Open a PNG or JPEG, drop an image here, or paste a screenshot.",
    full: "Full image", fit: "Fit", tip: "Drag over the image to read an area. Press Esc to cancel a selection.",
    mode: "Mode", auto: "Auto-detect", printed: "Printed label", handwritten: "Handwriting", grid: "Grid",
    code: "Code", text: "Text", cells: "Cells", again: "Read again", copy: "Copy text",
    characters: "characters", working: "Reading locally… The first run can take a few seconds.",
    select: "Drag to select an area or choose Full image.", idle: "Waiting for an image.",
    ready: "Ready to edit or copy.", review: "Check the result for uncertain characters.",
    copied: "Copied to clipboard.", copyError: "Copy failed. Select the text and press Ctrl+C.",
    missing: "Could not connect to CodeVision Plus. Run Install.cmd in the browser folder, then try again.",
    captureError: "Could not capture this tab. Try the shortcut on a regular page or paste a screenshot.",
    expired: "This capture expired. Take a new screenshot or open an image.",
    invalid: "Open a valid PNG or JPEG image.", noText: "No text found. Try a tighter selection or another mode.",
    sizeError: "Select a smaller region.", timeout: "Recognition timed out. Try selecting a smaller area.",
    gridError: "Check the grid boundaries and the number of cells (2–8).",
    systemError: "Windows could not read this text. Check OCR language support or try another mode.",
    unavailable: "The local models or dependencies could not be loaded. Check the Plus installation.",
    failed: "Could not read this image. Try a smaller selection or another mode."
  },
  zh: {
    privacy: "仅在本机处理", open: "打开图片", source: "截图", result: "识别结果",
    empty: "打开 PNG 或 JPEG 图片，也可拖入图片或粘贴截图。", full: "识别整图", fit: "适应窗口",
    tip: "在图上拖动即可识别选区。按 Esc 取消框选。",
    mode: "识别模式", auto: "自动匹配", printed: "电脑字体", handwritten: "无格手写", grid: "分格手写",
    code: "代码截图", text: "中英文文本", cells: "格数", again: "重新识别", copy: "复制结果",
    characters: "个字符", working: "正在本机识别，首次运行可能需要几秒钟。", select: "请拖动框选区域，或点击「识别整图」。",
    idle: "等待图片。", ready: "可编辑或复制结果。", review: "部分字符不确定，请核对结果。",
    copied: "已复制到剪贴板。", copyError: "复制失败，请选中文字后按 Ctrl+C。",
    missing: "无法连接本地识别引擎。请运行 browser 文件夹中的 Install.cmd，再重试。",
    captureError: "无法截取此页面。请在普通网页上使用快捷键，或粘贴截图。",
    expired: "本次截图已失效，请重新截图或打开图片。", invalid: "请打开有效的 PNG 或 JPEG 图片。",
    noText: "未检测到文字。请框选文字区域或更换模式。", sizeError: "请框选较小的区域。",
    timeout: "识别超时，请缩小选区重试。", gridError: "请检查分格边界及格数（2–8）。",
    systemError: "Windows 未能识别此段文字，请检查系统语言支持或切换其他模式。",
    unavailable: "无法加载本地模型或运行库，请检查 Plus 安装。", failed: "识别失败，请缩小选区或改用其他模式。"
  }
};

const $ = id => document.getElementById(id);
const frame = $("frame"), viewer = $("viewer"), selection = $("selection");
const output = $("text"), mode = $("mode"), cells = $("cells");
let lang = "en", message = "idle", detected = "", image, zoom = false, region, drag;
let generation = 0, port, timer, ongoing = false, loadNumber = 0, selectOnly = false;
const t = key => labels[lang][key] || labels[lang].failed;
const count = () => {
  const n = Array.from(output.value).length;
  $("count").textContent = n + " " + (lang === "en" && n === 1 ? "character" : t("characters"));
  $("copy").disabled = !n;
};

function status(key, state = "") {
  message = key;
  $("status").textContent = t(key);
  $("status").dataset.state = state;
}

function translate() {
  document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
  $("lang").textContent = lang === "en" ? "中文" : "English";
  $("lang").lang = lang === "en" ? "zh-CN" : "en";
  document.querySelectorAll("[data-t]").forEach(n => n.textContent = t(n.dataset.t));
  $("zoom").textContent = zoom ? t("fit") : "100%";
  $("retryRead").title = t("again");
  $("type").textContent = detected ? t(detected) : "";
  output.setAttribute("aria-label", t("result"));
  cells.setAttribute("aria-label", t("cells"));
  cells.options[0].textContent = t("cells") + " · " + (lang === "en" ? "Auto" : "自动");
  status(message, $("status").dataset.state);
  count();
}

function select(box) {
  selection.hidden = !box;
  if (!box) return;
  const {x, y, w, h} = box;
  Object.assign(selection.style, {
    left: 100*x/image.width+"%", top: 100*y/image.height+"%",
    width: 100*w/image.width+"%", height: 100*h/image.height+"%"
  });
}

function layout() {
  if (!image) return;
  const scale = zoom ? 1 : Math.min((viewer.clientWidth-32)/image.width, (viewer.clientHeight-32)/image.height, 2);
  frame.style.width = Math.max(1, Math.round(image.width*scale)) + "px";
  frame.style.height = Math.max(1, Math.round(image.height*scale)) + "px";
  const area = region || {w: image.width, h: image.height};
  $("size").textContent = area.w + " × " + area.h;
  $("zoom").textContent = zoom ? t("fit") : "100%";
}

function point(e) {
  const r = frame.getBoundingClientRect();
  const relative = (v, size) => Math.max(0, Math.min(1, v / size));
  return [Math.round(image.width * relative(e.clientX-r.left, r.width)),
          Math.round(image.height * relative(e.clientY-r.top, r.height))];
}
function box(e) {
  const [x0,y0] = drag.start, [x1,y1] = point(e);
  return {x: Math.min(x0,x1), y: Math.min(y0,y1), w: Math.abs(x1-x0), h: Math.abs(y1-y0)};
}
function cancel() {
  if (drag && frame.hasPointerCapture(drag.pointer)) frame.releasePointerCapture(drag.pointer);
  drag = null;
  select(region);
}
frame.onpointerdown = e => {
  if (e.button || drag || !image) return;
  e.preventDefault();
  frame.setPointerCapture(e.pointerId);
  drag = {start: point(e), pointer: e.pointerId};
};
frame.onpointermove = e => { if (drag?.pointer === e.pointerId) select(box(e)); };
frame.onpointercancel = cancel;
frame.onpointerup = e => {
  if (drag?.pointer !== e.pointerId) return;
  const area = box(e);
  if (area.w >= 6 && area.h >= 6) {
    region = area;
    selectOnly = false;
    layout();
    read();
  }
  cancel();
};
new ResizeObserver(layout).observe(viewer);

function closeHost() {
  clearTimeout(timer);
  const old = port;
  port = null;
  old?.disconnect();
}
function finish(key, state) {
  clearTimeout(timer);
  ongoing = false;
  output.readOnly = false;
  $("retryRead").disabled = !image;
  status(key, state);
  count();
  if (port) timer = setTimeout(closeHost, 60000);
}
function connect() {
  const host = chrome.runtime.connectNative("com.codevision.plus");
  port = host;
  host.onDisconnect.addListener(() => {
    void chrome.runtime.lastError;
    if (host !== port) return;
    port = null;
    if (ongoing) finish("missing", "error");
  });
  host.onMessage.addListener(reply => {
    if (port !== host || reply.id !== generation) return;
    if (!reply.ok) return finish(reply.error || "failed", "error");
    detected = reply.mode;
    $("type").textContent = t(detected);
    output.value = reply.text;
    output.wrap = detected === "text" ? "soft" : "off";
    output.scrollTop = output.scrollLeft = 0;
    finish(reply.review ? "review" : "ready", reply.review ? "" : "ok");
  });
}

function reset() {
  ++generation;
  if (ongoing) closeHost();
  clearTimeout(timer);
  ongoing = false;
  output.readOnly = false;
  detected = $("type").textContent = output.value = "";
  count();
}

function read() {
  if (!image || selectOnly) return;
  reset();
  const {x,y,w,h} = region || {x: 0, y: 0, w: image.width, h: image.height};
  const scale = Math.min(1, 4096/Math.max(w,h), Math.sqrt(8000000/(w*h)));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.floor(w*scale));
  canvas.height = Math.max(1, Math.floor(h*scale));
  const ctx = canvas.getContext("2d", {alpha:false});
  ctx.fillStyle = "white";
  ctx.fillRect(0,0,canvas.width,canvas.height);
  ctx.drawImage(image, x,y,w,h, 0,0,canvas.width,canvas.height);
  const png = canvas.toDataURL("image/png").split(",")[1];
  if (!png || png.length > 24*1024*1024) return finish("sizeError", "error");
  ongoing = output.readOnly = $("retryRead").disabled = true;
  status("working","busy");
  try {
    if (!port) connect();
    port.postMessage({id: generation, mode: mode.value, cells: mode.value === "grid" && cells.value ? +cells.value : null, png});
    timer = setTimeout(() => { closeHost(); finish("timeout", "error"); }, 45000);
  } catch {
    closeHost();
    finish("missing", "error");
  }
}

async function load(source, choose = false) {
  const task = ++loadNumber;
  const img = new Image();
  img.src = source;
  try { await img.decode(); }
  catch { if (task === loadNumber) status("invalid", "error"); return; }
  if (task !== loadNumber) return;
  cancel();
  reset();
  image = img;
  $("shot").src = source;
  zoom = false;
  selectOnly = choose;
  $("empty").hidden = true;
  frame.hidden = $("full").disabled = $("zoom").disabled = false;
  $("retryRead").disabled = choose;
  region = null;
  select(null);
  layout();
  if (choose) {
    closeHost();
    status("select");
  } else read();
}
async function openFile(file) {
  if (!file) return;
  if (!["image/png", "image/jpeg"].includes(file.type) || file.size > 32*1024*1024) return status("invalid", "error");
  const url = URL.createObjectURL(file);
  try { await load(url); await $("shot").decode(); }
  catch { status("invalid", "error"); }
  finally { URL.revokeObjectURL(url); }
}

$("openFile").onclick = () => $("file").click();
$("file").onchange = e => { openFile(e.target.files[0]); e.target.value = ""; };
document.ondragover = e => e.preventDefault();
document.ondrop = e => { e.preventDefault(); openFile(e.dataTransfer.files[0]); };
document.onpaste = e => {
  const file = e.clipboardData.files[0];
  if (file) { e.preventDefault(); openFile(file); }
};
$("full").onclick = () => { region = null; selectOnly = false; cancel(); layout(); read(); };
$("zoom").onclick = () => { zoom = !zoom; layout(); };
$("retryRead").onclick = read;
mode.onchange = () => { cells.hidden = mode.value !== "grid"; read(); };
cells.onchange = read;
cells.add(new Option("", ""));
for (let i = 2; i <= 8; i++) cells.add(new Option(String(i), String(i)));
$("lang").onclick = () => {
  lang = lang === "en" ? "zh" : "en";
  translate();
  chrome.storage.local.set({language:lang});
};
output.oninput = () => { count(); status("ready"); };
async function copy() {
  if (!output.value) return;
  try {
    await navigator.clipboard.writeText(output.value);
    status("copied", "ok");
  } catch {
    output.select();
    status("copyError", "error");
  }
}
$("copy").onclick = copy;
document.onkeydown = e => {
  if (e.key === "Escape") cancel();
  if (e.ctrlKey && e.key === "Enter") { e.preventDefault(); copy(); }
};
window.addEventListener("pagehide", closeHost);

async function init() {
  const {language} = await chrome.storage.local.get("language");
  lang = language === "zh" ? "zh" : "en";
  translate();
  if (!location.hash) return;
  const token = location.hash.slice(1);
  let data;
  try { data = await chrome.runtime.sendMessage({kind:"take", token}); }
  catch { data = null; }
  history.replaceState(null, "", location.pathname);
  if (loadNumber) return;
  if (!data?.shot) return status(data ? "captureError" : "expired", "error");
  await load(data.shot, data.selectFirst);
}
init();
