"use strict";
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const NAME_RE = /^[A-Za-z0-9._-]+$/;

let STATUS = { schedulers: ["constant", "constant_with_warmup", "linear", "cosine", "cosine_with_restarts", "polynomial"] };
let MODELS = [];
let CONFIGS = [];

// ---------------- 共用 ----------------
async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  let body = null;
  try { body = await res.json(); } catch { /* 非 JSON */ }
  if (!res.ok) {
    const e = new Error((body && body.message) || `${res.status} ${res.statusText}`);
    e.errors = (body && body.errors) || [];
    throw e;
  }
  return body;
}
let toastTimer;
function toast(msg, isError = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = "toast" + (isError ? " error" : "");
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), isError ? 7000 : 3000);
}
function fmtBytes(n) {
  if (!n) return "0 B";
  const u = ["B", "KB", "MB", "GB", "TB"];
  const i = Math.min(u.length - 1, Math.floor(Math.log(n) / Math.log(1024)));
  return (n / 1024 ** i).toFixed(i >= 3 ? 2 : i ? 1 : 0) + " " + u[i];
}
function fmtDur(sec) {
  if (sec == null || !Number.isFinite(sec)) return "—";
  sec = Math.max(0, Math.round(sec));
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  return h ? `${h}時${String(m).padStart(2, "0")}分` : m ? `${m}分${String(s).padStart(2, "0")}秒` : `${s}秒`;
}
function fmtTime(ts) {
  if (!ts) return "—";
  const d = new Date(ts * 1000);
  const p = (n) => String(n).padStart(2, "0");
  return `${d.getMonth() + 1}/${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}
const STATUS_TEXT = { running: "訓練中", done: "完成", failed: "失敗", stopped: "已停止", lost: "中斷（伺服器重啟）" };

function fillSelect(sel, items, { empty, keep = true } = {}) {
  const cur = sel.value;
  sel.innerHTML = "";
  if (empty != null) sel.add(new Option(empty, ""));
  for (const it of items) sel.add(new Option(it, it));
  if (keep && [...sel.options].some((o) => o.value === cur)) sel.value = cur;
}

async function refreshLists() {
  [CONFIGS, MODELS] = await Promise.all([api("/api/configs"), api("/api/models")]);
  fillSelect($("#cfgSelect"), CONFIGS, { empty: "（空）新增配置" });
  fillSelect($("#trainSelect"), CONFIGS, { empty: "請選擇…" });
  fillSelect($("#delSelect"), CONFIGS, { empty: "請選擇…" });
  renderModelTable();
}

async function refreshStatus() {
  try { STATUS = await api("/api/status"); } catch { return; }
  const g = $("#globalStatus");
  const parts = [];
  if (STATUS.training) parts.push(`<span class="dot"></span>訓練中：${esc(STATUS.training_config)}`);
  if (STATUS.downloading) parts.push(`<span class="dot"></span>下載中：${esc(STATUS.downloading)}`);
  g.innerHTML = parts.join("　");
  const b = $("#banner");
  if (!STATUS.unsloth_installed) {
    b.hidden = false;
    b.textContent = "⚠️ 這個環境沒有安裝 Unsloth，可以管理配置與下載模型，但無法訓練。請用 Dockerfile 建置的映像執行。";
  } else b.hidden = true;
  updateTrainButton();
}

// ---------------- 分頁 ----------------
function showPage(name) {
  $$(".tab").forEach((t) => t.classList.toggle("active", t.dataset.page === name));
  $$(".page").forEach((p) => p.classList.toggle("active", p.id === "page-" + name));
  try { localStorage.setItem("unsloth.page", name); } catch { /* 無痕模式 */ }
  if (name === "train") { refreshHistory(); if (RUN.id) pollRun(); }
  if (name === "download") { refreshLists(); pollDownload(); }
  if (name === "models") refreshLists();
}
$$(".tab").forEach((t) => t.addEventListener("click", () => showPage(t.dataset.page)));

// =====================================================================
// 1. 配置
// =====================================================================
const CFG_FIELDS = [
  { path: "model", label: "底模", hint: "models/ 底下的路徑", type: "model" },
  { path: "data_multiple", label: "訓練輪數", key: "data_multiple", type: "int" },
  { path: "vision", label: "圖文模型 (vision)", hint: "true = FastModel，只訓練語言層", type: "bool" },
  { path: "placeholder", label: "Placeholder", hint: "一行一個，例如 <think>", type: "list" },
  { group: "parameter", fields: [
    { path: "parameter.learn_rate", label: "學習率", type: "num" },
    { path: "parameter.learn_type", label: "學習率排程", type: "sched" },
    { path: "parameter.warmup", label: "Warmup 比例", hint: "0 ~ 1，constant 時不生效", type: "num" },
    { path: "parameter.batch", label: "Batch", type: "int" },
    { path: "parameter.accumulate", label: "梯度累積", type: "int" },
    { path: "parameter.dropout", label: "Dropout", hint: "維持 0 才走快速 kernel", type: "num" },
    { path: "parameter.report_time", label: "每幾步記錄一次", type: "int" },
  ] },
  { group: "parameter.lora", fields: [
    { path: "parameter.lora.enable", label: "啟用 LoRA", hint: "目前只支援 true", type: "bool" },
    { path: "parameter.lora.decomposed", label: "DoRA (decomposed)", type: "bool" },
    { path: "parameter.lora.quant", label: "4-bit QLoRA (quant)", type: "bool" },
    { path: "parameter.lora.rank", label: "Rank", type: "int" },
    { path: "parameter.lora.scale", label: "Scale", hint: "alpha = rank × scale", type: "num" },
  ] },
];
const TEMPLATE_CFG = () => ({
  model: "", name: "", data_multiple: 3,
  parameter: { learn_rate: 1e-4, learn_type: "cosine",
    lora: { enable: true, decomposed: false, quant: false, rank: 64, scale: 2.0 },
    batch: 1, accumulate: 2, dropout: 0, warmup: 0.03, report_time: 10 },
  vision: false, placeholder: [],
});

const C = {
  mode: "new",          // new | update
  name: "",
  cfg: null,            // config 物件 (可能含錯誤欄位，交給後端驗證)
  view: "form",
  files: { config: null, train: null, template: null, token_decoder: null },   // 新選的檔案
  existing: {},         // 既有配置的檔案內容
  remove: { template: false, token_decoder: false },
  trainStats: null,
  template: null, tokenDecoder: null,
  dirty: false,
};

function getPath(o, p) { return p.split(".").reduce((a, k) => (a && typeof a === "object" ? a[k] : undefined), o); }
function setPath(o, p, v) {
  const ks = p.split(".");
  let cur = o;
  for (const k of ks.slice(0, -1)) {
    if (typeof cur[k] !== "object" || cur[k] === null || Array.isArray(cur[k])) cur[k] = {};
    cur = cur[k];
  }
  cur[ks.at(-1)] = v;
}
function markDirty(v = true) { C.dirty = v; $("#cfgDirty").hidden = !v; }

function fieldHTML(f) {
  const v = getPath(C.cfg, f.path);
  const id = "f_" + f.path.replace(/\./g, "_");
  const key = `<code>${esc(f.path.split(".").at(-1))}</code>`;
  const hint = f.hint ? `<small>${esc(f.hint)}</small>` : "";
  if (f.type === "bool") {
    return `<label class="f check" data-path="${f.path}"><input type="checkbox" id="${id}" ${v === true ? "checked" : ""}>
      <div><span>${esc(f.label)} ${key}</span>${hint}${typeof v !== "boolean" ? `<small class="warn">目前值：${esc(JSON.stringify(v))}</small>` : ""}</div></label>`;
  }
  if (f.type === "sched") {
    const opts = STATUS.schedulers.map((s) => `<option ${s === v ? "selected" : ""}>${s}</option>`).join("");
    const extra = v && !STATUS.schedulers.includes(v) ? `<option selected value="${esc(v)}">${esc(v)}（不合法）</option>` : "";
    return `<label class="f" data-path="${f.path}"><span>${esc(f.label)} ${key}</span><select id="${id}">${extra}${opts}</select>${hint}</label>`;
  }
  if (f.type === "model") {
    const opts = MODELS.filter((m) => m.kind !== "temp")
      .map((m) => `<option value="${esc(m.path)}" label="${m.kind === "trained" ? "訓練好的模型" : "底模"}">`).join("");
    return `<label class="f" data-path="${f.path}"><span>${esc(f.label)} ${key}</span>
      <input id="${id}" list="modelList" value="${esc(v ?? "")}" placeholder="Qwen/Qwen3-14B-Base" spellcheck="false" autocomplete="off">
      <datalist id="modelList">${opts}</datalist>${hint}</label>`;
  }
  if (f.type === "list") {
    const text = Array.isArray(v) ? v.join("\n") : JSON.stringify(v ?? "");
    return `<label class="f" data-path="${f.path}"><span>${esc(f.label)} ${key}</span>
      <textarea id="${id}" rows="2" spellcheck="false">${esc(text)}</textarea>${hint}</label>`;
  }
  const shown = v === undefined || v === null ? "" : typeof v === "number" ? String(v) : JSON.stringify(v);
  return `<label class="f" data-path="${f.path}"><span>${esc(f.label)} ${key}</span>
    <input id="${id}" inputmode="decimal" value="${esc(shown)}" spellcheck="false" autocomplete="off">${hint}</label>`;
}

function renderCfgForm() {
  const form = $("#cfgForm"), json = $("#cfgJson");
  $("#cfgEmpty").hidden = !!C.cfg;
  form.hidden = !C.cfg || C.view !== "form";
  json.hidden = !C.cfg || C.view !== "json";
  $$(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === C.view));
  if (!C.cfg) { $("#cfgCalc").textContent = ""; return; }
  if (C.view === "json") {
    if (document.activeElement !== json) json.value = JSON.stringify(C.cfg, null, 4);
  } else {
    form.innerHTML = CFG_FIELDS.map((f) => f.group
      ? `<fieldset><legend>${esc(f.group)}</legend>${f.fields.map(fieldHTML).join("")}</fieldset>`
      : fieldHTML(f)).join("");
  }
  renderCalc();
}

function readField(f, input) {
  if (f.type === "bool") return input.checked;
  if (f.type === "sched" || f.type === "model") return input.value.trim();
  if (f.type === "list") return input.value.split("\n").map((s) => s.trim()).filter(Boolean);
  const s = input.value.trim();
  if (s === "") return null;
  const n = Number(s);
  return Number.isFinite(n) ? n : s;   // 非數字原樣送出，讓後端報錯
}
const ALL_FIELDS = CFG_FIELDS.flatMap((f) => f.fields || [f]);
$("#cfgForm").addEventListener("input", (e) => {
  const lab = e.target.closest("[data-path]");
  if (!lab) return;
  const f = ALL_FIELDS.find((x) => x.path === lab.dataset.path);
  setPath(C.cfg, f.path, readField(f, e.target));
  markDirty();
  scheduleValidate();
  renderCalc();
});
$("#cfgJson").addEventListener("input", (e) => {
  try {
    const obj = JSON.parse(e.target.value);
    C.cfg = obj;
    if (C.name) C.cfg.name = C.name;
    markDirty();
    scheduleValidate();
    renderCalc();
  } catch (err) {
    showCfgErrors([`JSON 語法錯誤：${err.message}`]);
  }
});
$$(".seg-btn").forEach((b) => b.addEventListener("click", () => { C.view = b.dataset.view; renderCfgForm(); }));

function renderCalc() {
  const cfg = C.cfg, el = $("#cfgCalc");
  if (!cfg) { el.textContent = ""; return; }
  const p = cfg.parameter || {}, l = p.lora || {};
  const bits = [];
  if (Number.isFinite(l.rank) && Number.isFinite(l.scale)) bits.push(`alpha = ${l.rank} × ${l.scale} = <b>${+(l.rank * l.scale).toFixed(4)}</b>`);
  const n = C.trainStats && C.trainStats.count;
  if (n && Number.isInteger(p.batch) && Number.isInteger(p.accumulate) && Number.isInteger(cfg.data_multiple)) {
    const per = Math.ceil(n / (p.batch * p.accumulate));
    const total = per * cfg.data_multiple;
    bits.push(`預計 ceil(${n} / (${p.batch}×${p.accumulate})) × ${cfg.data_multiple} = <b>${total}</b> 步`);
    if (p.learn_type !== "constant" && Number.isFinite(p.warmup)) bits.push(`warmup ${Math.floor(total * p.warmup)} 步`);
    if (total < 30) bits.push(`<span class="warn">更新次數偏少，考慮把 accumulate 調小</span>`);
  }
  el.innerHTML = bits.join("　·　");
}

let validateTimer;
function scheduleValidate() { clearTimeout(validateTimer); validateTimer = setTimeout(validateNow, 300); }
async function validateNow() {
  if (!C.cfg) return showCfgErrors([]);
  const name = C.name || "";
  const cfg = JSON.parse(JSON.stringify(C.cfg));
  if (name) cfg.name = name;
  const errs = [];
  if (!name) errs.push("請輸入配置名稱");
  else if (!NAME_RE.test(name)) errs.push("配置名稱只能用英數字、點、底線、減號");
  try {
    const r = await api("/api/validate", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: name || "_", config: cfg }) });
    errs.push(...r.errors.filter((e) => name || !e.startsWith("'name'")));
  } catch (e) { errs.push(e.message); }
  if (!C.trainStats && C.mode === "new") errs.push("請上傳 train.jsonl");
  showCfgErrors(errs);
}
function showCfgErrors(errs) {
  $("#cfgErrors").innerHTML = errs.map((e) => `<li>${esc(e)}</li>`).join("");
  $$("#cfgForm [data-path]").forEach((lab) => {
    const p = lab.dataset.path;
    lab.classList.toggle("bad", errs.some((e) => e.includes(`'${p}'`) || (p === "parameter.lora.scale" && e.startsWith("rank x scale"))));
  });
}

// ---- 檔案預覽 ----
function renderUploads() {
  for (const box of $$(".upload")) {
    const kind = box.dataset.kind;
    const f = C.files[kind];
    const st = $(".up-state", box), rm = $(".up-remove", box);
    let text = "", has = false;
    if (f) { text = `新檔案：${f.name}（${fmtBytes(f.size)}）`; has = true; }
    else if (C.mode === "update" && C.existing[kind] && !C.remove[kind]) { text = "使用已存的檔案"; has = true; }
    else if (C.remove[kind]) text = "存檔時移除";
    else text = { config: "未選擇", train: "未選擇", template: "未選擇（用底模內建）", token_decoder: "未選擇（不加新 token）" }[kind];
    st.textContent = text;
    box.classList.toggle("has", has);
    if (rm) rm.hidden = !has;
  }
  $("#cfgName").value = C.name;
  $("#cfgName").disabled = C.mode === "update";
}
function renderTemplatePreview() {
  const tpl = $("#tplPreview");
  if (C.template != null) { tpl.textContent = C.template; tpl.classList.remove("muted"); }
  else { tpl.textContent = "（沒有 chat_template.jinja，會使用底模內建的模板）"; tpl.classList.add("muted"); }
  $("#tdWrap").hidden = C.tokenDecoder == null;
  $("#tdPreview").textContent = C.tokenDecoder ?? "";
}
function renderTrainPreview() {
  const s = C.trainStats, sum = $("#trainSummary"), list = $("#trainPreview");
  $("#trainProblems").innerHTML = "";
  list.innerHTML = "";
  if (!s) { sum.textContent = "（沒有）"; return; }
  const roles = Object.entries(s.roles || {}).map(([k, v]) => `${k} ${v}`).join("、");
  sum.innerHTML = `共 <b>${s.count}</b> 筆、${fmtBytes(s.size)}${roles ? "；訊息數：" + esc(roles) : ""}。顯示前 ${s.preview.length} 筆，<span class="msg-learn-hint">綠底</span> = 會被學習的最後一則 assistant 回覆。`;
  $("#trainProblems").innerHTML = (s.problems || []).slice(0, 20).map((p) => `<li>第 ${p.line} 行：${esc(p.message)}</li>`).join("")
    + (s.problems.length > 20 ? `<li>…另有 ${s.problems.length - 20} 個問題</li>` : "");
  for (const it of s.preview) {
    const box = document.createElement("div");
    box.className = "chat";
    if (it.error && !it.messages) {
      box.innerHTML = `<div class="chat-line">第 ${it.line} 行 · <span class="warn">${esc(it.error)}</span></div><pre class="code">${esc(it.raw)}</pre>`;
    } else {
      const msgs = it.messages;
      box.innerHTML = `<div class="chat-line">第 ${it.line} 行 · ${msgs.length} 則訊息${it.error ? ` · <span class="warn">${esc(it.error)}</span>` : ""}</div>` +
        msgs.map((m, i) => `<div class="msg ${i === msgs.length - 1 && m.role === "assistant" ? "learn" : ""}">
          <div class="role ${esc(m.role)}">${esc(m.role)}</div><div class="content">${esc(typeof m.content === "string" ? m.content : JSON.stringify(m.content))}</div></div>`).join("");
    }
    list.appendChild(box);
  }
}

// 與後端 jsonl_stats 相同的檢查 (前端預覽用)
async function statsFromFile(file) {
  const LIMIT = 64 * 1024 * 1024;
  const text = await (file.size > LIMIT ? file.slice(0, LIMIT) : file).text();
  const lines = text.split("\n");
  if (file.size > LIMIT) lines.pop();
  const out = { count: 0, size: file.size, roles: {}, problems: [], preview: [], partial: file.size > LIMIT };
  lines.forEach((line, i) => {
    if (!line.trim()) return;
    out.count++;
    const lineno = i + 1;
    try {
      const obj = JSON.parse(line);
      const msgs = obj && obj.messages;
      if (!Array.isArray(msgs) || !msgs.length) throw new Error("缺少 messages 陣列");
      for (const m of msgs) {
        if (!m || typeof m.role !== "string") throw new Error("messages 裡有項目缺少 role");
        if (typeof m.content !== "string") throw new Error(`role=${m.role} 的 content 不是字串 (${typeof m.content})`);
        out.roles[m.role] = (out.roles[m.role] || 0) + 1;
      }
      if (msgs.at(-1).role !== "assistant") throw new Error("最後一則不是 assistant (這筆會整段都被學習)");
      if (out.preview.length < 30) out.preview.push({ line: lineno, messages: msgs });
    } catch (e) {
      if (out.problems.length < 50) out.problems.push({ line: lineno, message: e.message });
      if (out.preview.length < 30) out.preview.push({ line: lineno, raw: line.slice(0, 2000), error: e.message });
    }
  });
  return out;
}

for (const box of $$(".upload")) {
  const kind = box.dataset.kind;
  const input = $("input[type=file]", box);
  input.addEventListener("change", async () => {
    const f = input.files[0];
    if (!f) return;
    if (kind === "config") {
      try {
        const obj = JSON.parse(await f.text());
        C.cfg = obj;
        if (C.mode === "new" && !C.name && typeof obj.name === "string") C.name = obj.name;
        if (C.name) C.cfg.name = C.name;
        C.files.config = f;
        renderCfgForm();
        scheduleValidate();
      } catch (e) {
        toast(`config.json 不是合法 JSON：${e.message}`, true);
        input.value = "";
        return;
      }
    } else if (kind === "train") {
      C.files.train = f;
      C.trainStats = await statsFromFile(f);
      renderTrainPreview();
      renderCalc();
      scheduleValidate();
    } else if (kind === "template") {
      C.files.template = f; C.remove.template = false;
      C.template = await f.text();
      renderTemplatePreview();
    } else if (kind === "token_decoder") {
      const text = await f.text();
      try { JSON.parse(text); } catch (e) { toast(`token_decoder.json 不是合法 JSON：${e.message}`, true); input.value = ""; return; }
      C.files.token_decoder = f; C.remove.token_decoder = false;
      C.tokenDecoder = text;
      renderTemplatePreview();
    }
    markDirty();
    renderUploads();
  });
  // 整個框都是上傳區：點擊 / Enter / 空白鍵開檔案選擇，也可以直接把檔案拖進來
  box.tabIndex = 0;
  box.setAttribute("role", "button");
  box.addEventListener("click", (e) => { if (!e.target.closest(".up-remove")) input.click(); });
  box.addEventListener("keydown", (e) => {
    if ((e.key === "Enter" || e.key === " ") && e.target === box) { e.preventDefault(); input.click(); }
  });
  box.addEventListener("dragover", (e) => { e.preventDefault(); box.classList.add("drag"); });
  box.addEventListener("dragleave", (e) => { if (!box.contains(e.relatedTarget)) box.classList.remove("drag"); });
  box.addEventListener("drop", (e) => {
    e.preventDefault();
    box.classList.remove("drag");
    if (!e.dataTransfer.files.length) return;
    const dt = new DataTransfer();
    dt.items.add(e.dataTransfer.files[0]);
    input.files = dt.files;
    input.dispatchEvent(new Event("change"));
  });
  const rm = $(".up-remove", box);
  if (rm) rm.addEventListener("click", (e) => {
    e.stopPropagation();
    C.files[kind] = null;
    input.value = "";
    if (C.mode === "update") C.remove[kind] = true;
    if (kind === "template") C.template = null;
    if (kind === "token_decoder") C.tokenDecoder = null;
    renderTemplatePreview();
    markDirty();
    renderUploads();
  });
}

$("#cfgName").addEventListener("input", (e) => {
  C.name = e.target.value.trim();
  if (C.cfg) { C.cfg.name = C.name; if (C.view === "json") renderCfgForm(); }
  markDirty();
  scheduleValidate();
});

function resetNew() {
  Object.assign(C, { mode: "new", name: "", cfg: null, files: { config: null, train: null, template: null, token_decoder: null },
    existing: {}, remove: { template: false, token_decoder: false }, trainStats: null, template: null, tokenDecoder: null });
  $$(".upload input[type=file]").forEach((i) => (i.value = ""));
  markDirty(false);
  renderAll();
}
async function loadExisting(name) {
  const d = await api(`/api/configs/${encodeURIComponent(name)}`);
  Object.assign(C, { mode: "update", name, files: { config: null, train: null, template: null, token_decoder: null },
    remove: { template: false, token_decoder: false },
    cfg: d.config ?? null, trainStats: d.train, template: d.template, tokenDecoder: d.token_decoder,
    existing: { config: true, train: !!d.train, template: d.template != null, token_decoder: d.token_decoder != null } });
  if (!C.cfg && d.config_raw) { C.view = "json"; C.cfg = {}; $("#cfgJson").value = d.config_raw; }
  $$(".upload input[type=file]").forEach((i) => (i.value = ""));
  markDirty(false);
  renderAll();
  showCfgErrors(d.errors || []);
  if (!d.errors?.length) validateNow();
}
function renderAll() { renderUploads(); renderCfgForm(); renderTemplatePreview(); renderTrainPreview(); validateNow(); }

$("#cfgSelect").addEventListener("change", async (e) => {
  const v = e.target.value;
  if (C.dirty && !confirm("目前的修改還沒存檔，確定要切換嗎？")) { e.target.value = C.mode === "update" ? C.name : ""; return; }
  try { v ? await loadExisting(v) : resetNew(); } catch (err) { toast(err.message, true); }
});
$("#cfgReset").addEventListener("click", async () => {
  if (C.dirty && !confirm("放棄目前的修改？")) return;
  if (C.mode === "update") await loadExisting(C.name); else resetNew();
  toast("已退回");
});
$("#cfgSave").addEventListener("click", async () => {
  if (!C.cfg) return toast("請先上傳 config.json 或載入配置", true);
  if (!C.name || !NAME_RE.test(C.name)) return toast("請輸入合法的配置名稱（英數字、點、底線、減號）", true);
  if (C.mode === "new" && !C.files.train) return toast("新配置必須上傳 train.jsonl", true);
  C.cfg.name = C.name;
  const fd = new FormData();
  fd.append("name", C.name);
  fd.append("mode", C.mode);
  fd.append("config", JSON.stringify(C.cfg));
  fd.append("remove_template", C.remove.template ? "true" : "false");
  fd.append("remove_token_decoder", C.remove.token_decoder ? "true" : "false");
  for (const k of ["train", "template", "token_decoder"]) if (C.files[k]) fd.append(k, C.files[k], C.files[k].name);
  const btn = $("#cfgSave");
  btn.disabled = true; btn.textContent = "存檔中…";
  try {
    const r = await api("/api/configs", { method: "POST", body: fd });
    markDirty(false);
    await refreshLists();
    $("#cfgSelect").value = C.name;
    await loadExisting(C.name);
    toast(["已存檔：" + C.name, ...(r.warnings || [])].join("\n"));
  } catch (e) {
    showCfgErrors(e.errors.length ? e.errors : [e.message]);
    toast(e.message + (e.errors.length ? "\n" + e.errors.slice(0, 3).join("\n") : ""), true);
  } finally {
    btn.disabled = false; btn.textContent = "存檔";
  }
});
window.addEventListener("beforeunload", (e) => { if (C.dirty) { e.preventDefault(); e.returnValue = ""; } });

// =====================================================================
// 2. 訓練
// =====================================================================
const STAGES = [
  ["import", "載入 Unsloth"], ["measure", "量測資料長度"], ["load", "載入模型"], ["lora", "套用 LoRA"],
  ["dataset", "處理資料集"], ["train", "訓練中"], ["merge", "合併存檔"], ["done", "完成"],
];
const RUN = { id: null, timer: null, data: null, compare: null, cfgInfo: null };

function updateTrainButton() {
  const name = $("#trainSelect").value;
  const ok = name && STATUS.unsloth_installed !== false && !STATUS.training && RUN.cfgInfo && !RUN.cfgInfo.errors?.length;
  $("#trainStart").disabled = !ok;
  $("#trainStart").title = !name ? "請先選擇配置" : STATUS.training ? "已經有訓練在跑" :
    STATUS.unsloth_installed === false ? "沒有安裝 Unsloth" : RUN.cfgInfo?.errors?.length ? "配置有錯誤" : "";
}

$("#trainSelect").addEventListener("change", async (e) => {
  const name = e.target.value;
  RUN.cfgInfo = null;
  updateTrainButton();
  const box = $("#trainCfgInfo");
  if (!name) { box.className = "card muted"; box.textContent = "選擇配置後才能開始訓練。"; refreshHistory(); return; }
  box.textContent = "讀取中…";
  try {
    const d = await api(`/api/configs/${encodeURIComponent(name)}`);
    RUN.cfgInfo = d;
    const c = d.config || {}, p = c.parameter || {}, l = p.lora || {};
    const n = d.train?.count;
    const steps = n && p.batch && p.accumulate ? Math.ceil(n / (p.batch * p.accumulate)) * c.data_multiple : null;
    box.className = "card";
    box.innerHTML = `<div class="nums">
      <span>底模 <b>${esc(c.model)}</b></span><span>資料 <b>${n ?? "—"}</b> 筆</span>
      <span>輪數 <b>${esc(c.data_multiple)}</b></span><span>預計 <b>${steps ?? "—"}</b> 步</span>
      <span>學習率 <b>${esc(p.learn_rate)}</b>（${esc(p.learn_type)}）</span>
      <span>LoRA r=<b>${esc(l.rank)}</b> α=<b>${l.rank && l.scale ? +(l.rank * l.scale).toFixed(3) : "—"}</b>${l.decomposed ? " DoRA" : ""}${l.quant ? " 4-bit" : " 16-bit"}</span>
      <span>batch <b>${esc(p.batch)}</b> × 累積 <b>${esc(p.accumulate)}</b></span>
      ${c.vision ? "<span>圖文模型</span>" : ""}
      ${d.template != null ? "<span>自訂模板</span>" : ""}${d.token_decoder != null ? "<span>token_decoder</span>" : ""}
    </div>` + (d.errors?.length ? `<ul class="errors">${d.errors.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
      <div class="small muted">請到「配置」頁修正後再訓練。</div>` : "");
  } catch (err) { box.textContent = err.message; }
  updateTrainButton();
  refreshHistory();
});

$("#trainStart").addEventListener("click", async () => {
  const name = $("#trainSelect").value;
  if (!name) return;
  const btn = $("#trainStart");
  btn.disabled = true; btn.textContent = "啟動中…";
  try {
    const r = await api("/api/train", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name }) });
    toast("已開始訓練");
    await refreshStatus();
    openRun(r.run_id);
  } catch (e) {
    toast(e.message + (e.errors.length ? "\n" + e.errors.slice(0, 5).join("\n") : ""), true);
  } finally {
    btn.textContent = "開始訓練";
    updateTrainButton();
  }
});

$("#runStop").addEventListener("click", async () => {
  if (!RUN.id || !confirm("確定要停止訓練？目前進度不會存成模型。")) return;
  try { await api(`/api/runs/${encodeURIComponent(RUN.id)}/stop`, { method: "POST" }); toast("已送出停止訊號，正在清理…"); }
  catch (e) { toast(e.message, true); }
});

function openRun(id) {
  RUN.id = id;
  RUN.compare = null;
  $("#compareSelect").value = "";
  $("#runPanel").hidden = false;
  pollRun();
  $("#runPanel").scrollIntoView({ behavior: "smooth", block: "start" });
}

async function pollRun() {
  clearTimeout(RUN.timer);
  if (!RUN.id) return;
  let d;
  try { d = await api(`/api/runs/${encodeURIComponent(RUN.id)}`); } catch (e) { toast(e.message, true); return; }
  RUN.data = d;
  renderRun();
  if (d.meta.status === "running") RUN.timer = setTimeout(pollRun, 2000);
  else { refreshStatus(); refreshHistory(); }
}

function renderRun() {
  const { meta, events, last_step, log } = RUN.data;
  $("#runTitle").textContent = `${meta.config} · ${fmtTime(meta.started)}`;
  const st = $("#runStatus");
  st.textContent = STATUS_TEXT[meta.status] || meta.status;
  st.className = "badge " + meta.status;
  $("#runStop").hidden = meta.status !== "running";
  $("#runLogLink").href = `/api/runs/${encodeURIComponent(meta.id)}/log`;

  // 階段
  const seen = events.filter((e) => e.event === "stage").map((e) => e.name);
  const cur = seen.at(-1);
  const failed = meta.status === "failed" || meta.status === "stopped" || meta.status === "lost";
  $("#stages").innerHTML = STAGES.map(([k, label]) => {
    let cls = seen.includes(k) ? "past" : "";
    if (k === cur && meta.status === "running") cls = "now";
    if (k === cur && failed) cls = "bad";
    if (k === "done" && meta.status === "done") cls = "now";
    return `<li class="${cls}">${label}</li>`;
  }).join("");

  // 進度
  const logs = events.filter((e) => e.event === "log");
  const begin = events.find((e) => e.event === "begin");
  const info = Object.assign({}, ...events.filter((e) => e.event === "info"));
  const step = last_step?.step ?? 0;
  const max = last_step?.max_steps || begin?.max_steps || info.total_steps || 0;
  const pct = max ? Math.min(100, (step / max) * 100) : meta.status === "done" ? 100 : 0;
  $("#runBar").style.width = pct + "%";
  const now = meta.status === "running" ? Date.now() / 1000 : meta.ended || Date.now() / 1000;
  const elapsed = now - meta.started;
  let eta = null;
  if (begin && step > 0 && max && meta.status === "running") {
    const rate = (last_step.t - begin.t) / step;
    eta = rate * (max - step) - (Date.now() / 1000 - last_step.t);
  }
  const ll = logs.at(-1) || {};
  const nums = [
    `步數 <b>${step}</b> / ${max || "—"}（${pct.toFixed(1)}%）`,
    `輪 <b>${last_step?.epoch != null ? (+last_step.epoch).toFixed(2) : "—"}</b> / ${info.epochs ?? begin?.epochs ?? "—"}`,
    `Loss <b>${ll.loss != null ? ll.loss.toFixed(4) : "—"}</b>`,
    `學習率 <b>${ll.lr != null ? ll.lr.toExponential(2) : "—"}</b>`,
    `已經過 <b>${fmtDur(elapsed)}</b>`,
  ];
  if (eta != null) nums.push(`剩餘約 <b>${fmtDur(Math.max(0, eta))}</b>`);
  if (begin && step > 0) nums.push(`<b>${((last_step.t - begin.t) / step).toFixed(2)}</b> 秒/步`);
  if (info.max_seq_length) nums.push(`max_seq_length <b>${info.max_seq_length}</b>`);
  if (ll.mem_used_gb != null) nums.push(`記憶體 <b>${ll.mem_used_gb}</b> / ${ll.mem_total_gb} GB（峰值 ${ll.mem_peak_gb}）`);
  $("#runNums").innerHTML = nums.map((n) => `<span>${n}</span>`).join("");

  drawCharts(logs, max);
  const pre = $("#runLog");
  const atBottom = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 30;
  pre.textContent = log || "（還沒有輸出）";
  if (atBottom) pre.scrollTop = pre.scrollHeight;
  const err = events.find((e) => e.event === "error");
  const outPath = meta.output || events.find((e) => e.event === "output")?.path;
  $("#runOutput").innerHTML = [
    outPath ? `輸出：<code>${esc(outPath)}</code>${meta.status === "done" ? "" : "（未完成）"}` : "",
    err ? `<span class="warn">錯誤：${esc(err.message)}</span>` : "",
    meta.returncode != null && meta.status !== "done" ? `結束代碼 ${meta.returncode}` : "",
  ].filter(Boolean).join("　·　");
}

function ema(points, a = 0.15) {
  let v = null;
  return points.map((p) => ({ x: p.x, y: (v = v == null ? p.y : v + a * (p.y - v)) }));
}
function drawCharts(logs, max) {
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const s1 = css("--s1"), s2 = css("--s2"), muted = css("--muted");
  const pts = (k) => logs.filter((e) => e[k] != null).map((e) => ({ x: e.step, y: e[k] }));
  const loss = pts("loss");
  const series = [{ name: "loss", points: loss, color: s1, width: 1.5, opacity: loss.length > 8 ? 0.45 : 1 }];
  if (loss.length > 8) series.push({ name: "平滑", points: ema(loss), color: s1, width: 2.2 });
  if (RUN.compare) series.push({ name: "對照", points: RUN.compare, color: muted, width: 1.5, dash: "4 3", opacity: 0.8 });
  const empty = RUN.data.meta.status === "running" ? "等待第一筆記錄…" : "沒有記錄";
  MiniChart.draw($("#chartLoss"), series, { xMax: max, empty, tipFmt: (v) => v.toFixed(4) });
  MiniChart.draw($("#chartGrad"), [{ name: "grad norm", points: pts("grad_norm"), color: s2 }], { xMax: max, empty, tipFmt: (v) => v.toFixed(4) });
  MiniChart.draw($("#chartLR"), [{ name: "lr", points: pts("lr"), color: s1 }],
    { xMax: max, empty, zero: true, fmt: (v) => (v === 0 ? "0" : v.toExponential(1)), tipFmt: (v) => v.toExponential(3) });
  MiniChart.draw($("#chartMem"), [
    { name: "整機已用", points: pts("mem_used_gb"), color: s2 },
    { name: "本程式峰值", points: pts("mem_peak_gb"), color: s1 },
  ], { xMax: max, empty, zero: true, tipFmt: (v) => v.toFixed(2) + " GB" });
}

$("#compareSelect").addEventListener("change", async (e) => {
  const id = e.target.value;
  RUN.compare = null;
  if (id) {
    try {
      const d = await api(`/api/runs/${encodeURIComponent(id)}?log_lines=50`);
      RUN.compare = d.events.filter((x) => x.event === "log" && x.loss != null).map((x) => ({ x: x.step, y: x.loss }));
    } catch (err) { toast(err.message, true); }
  }
  if (RUN.data) renderRun();
});

async function refreshHistory() {
  const cfg = $("#historyAll").checked ? "" : $("#trainSelect").value;
  let runs = [];
  try { runs = await api("/api/runs" + (cfg ? `?config=${encodeURIComponent(cfg)}` : "")); } catch { return; }
  const tb = $("#historyTable tbody");
  if (!runs.length) {
    tb.innerHTML = `<tr class="empty-row"><td colspan="7">${cfg ? "這個配置還沒有訓練紀錄" : "還沒有訓練紀錄"}</td></tr>`;
  } else {
    tb.innerHTML = runs.map((r) => `<tr class="click ${r.id === RUN.id ? "sel" : ""}" data-id="${esc(r.id)}">
      <td>${fmtTime(r.started)}</td><td>${esc(r.config)}</td>
      <td><span class="badge ${esc(r.status)}">${esc(STATUS_TEXT[r.status] || r.status)}</span></td>
      <td>${r.step ?? "—"}${r.max_steps ? " / " + r.max_steps : ""}</td>
      <td>${r.last_loss != null ? r.last_loss.toFixed(4) : "—"}</td>
      <td>${fmtDur((r.ended || (r.status === "running" ? Date.now() / 1000 : r.started)) - r.started)}</td>
      <td>${r.status === "running" ? "" : `<button class="link" data-del="${esc(r.id)}">刪除紀錄</button>`}</td></tr>`).join("");
  }
  const cs = $("#compareSelect"), cur = cs.value;
  cs.innerHTML = `<option value="">無</option>` + runs.filter((r) => r.id !== RUN.id && r.last_loss != null)
    .map((r) => `<option value="${esc(r.id)}">${esc(r.config)} ${fmtTime(r.started)}</option>`).join("");
  if ([...cs.options].some((o) => o.value === cur)) cs.value = cur;
  // 第一次進來且有正在跑的訓練：自動打開
  if (!RUN.id) {
    const live = runs.find((r) => r.status === "running") || (STATUS.training && { id: STATUS.training });
    if (live) openRun(live.id);
  }
}
$("#historyAll").addEventListener("change", refreshHistory);
$("#historyTable").addEventListener("click", async (e) => {
  const del = e.target.closest("[data-del]");
  if (del) {
    e.stopPropagation();
    if (!confirm("刪除這次訓練紀錄（log 與圖表）？已訓練好的模型不會被刪除。")) return;
    try {
      await api(`/api/runs/${encodeURIComponent(del.dataset.del)}`, { method: "DELETE" });
      if (RUN.id === del.dataset.del) { RUN.id = null; $("#runPanel").hidden = true; }
      refreshHistory();
    } catch (err) { toast(err.message, true); }
    return;
  }
  const tr = e.target.closest("tr[data-id]");
  if (tr) { openRun(tr.dataset.id); refreshHistory(); }
});

// =====================================================================
// 3. 刪除
// =====================================================================
$("#delSelect").addEventListener("change", async (e) => {
  const name = e.target.value, info = $("#delInfo");
  $("#delBtn").disabled = !name;
  if (!name) { info.textContent = "選擇要刪除的配置。"; info.className = "muted"; return; }
  try {
    const [d, runs] = await Promise.all([api(`/api/configs/${encodeURIComponent(name)}`), api(`/api/runs?config=${encodeURIComponent(name)}`)]);
    const files = ["config.json", d.train && "train.jsonl", d.template != null && "chat_template.jinja", d.token_decoder != null && "token_decoder.json"].filter(Boolean);
    info.className = "";
    info.innerHTML = `<p>將刪除 <code>datas/${esc(name)}/</code>：${files.map((f) => `<code>${f}</code>`).join("、")}${d.train ? `（${d.train.count} 筆資料）` : ""}</p>
      <p class="muted small">底模：${esc(d.config?.model ?? "—")}；訓練紀錄 ${runs.length} 筆。已訓練好的模型（models/${esc(name)}_…）不會被刪除。</p>`;
  } catch (err) { info.textContent = err.message; }
});
$("#delBtn").addEventListener("click", async () => {
  const name = $("#delSelect").value;
  if (!name || !confirm(`確定要刪除配置「${name}」？這個動作無法復原。`)) return;
  try {
    const r = await api(`/api/configs/${encodeURIComponent(name)}?runs=${$("#delRuns").checked}`, { method: "DELETE" });
    toast(`已刪除 ${name}` + (r.removed_runs ? `，以及 ${r.removed_runs} 筆訓練紀錄` : ""));
    if (C.mode === "update" && C.name === name) resetNew();
    await refreshLists();
    $("#delSelect").dispatchEvent(new Event("change"));
  } catch (e) { toast(e.message, true); }
});

// =====================================================================
// 4. 下載
// =====================================================================
let dlTimer;
function renderModelTable() {
  const base = MODELS.filter((m) => m.kind === "base");
  const trained = MODELS.filter((m) => m.kind !== "base");
  const sum = (a) => fmtBytes(a.reduce((t, m) => t + (m.size || 0), 0));
  const sizeCell = (m) => fmtBytes(m.size);
  const warn = (m) => (m.complete ? "" : ' <span class="warn">沒有 safetensors</span>');
  const empty = (n, text) => `<tr class="empty-row"><td colspan="${n}">${text}</td></tr>`;

  $("#modelTable tbody").innerHTML = base.length
    ? base.map((m) => `<tr><td><code>${esc(m.path)}</code>${warn(m)}</td><td>${sizeCell(m)}</td></tr>`).join("")
    : empty(2, "還沒有下載任何底模");

  $("#baseTotal").textContent = base.length ? `${base.length} 個，共 ${sum(base)}` : "";
  $("#baseTable tbody").innerHTML = base.length
    ? base.map((m) => `<tr><td><code>${esc(m.path)}</code>${warn(m)}</td><td>${sizeCell(m)}</td>
        <td>${m.used_by.length ? m.used_by.map(esc).join("、") : '<span class="muted">—</span>'}</td>
        <td><button class="link" data-del-model="${esc(m.path)}">刪除</button></td></tr>`).join("")
    : empty(4, "還沒有下載任何底模");

  $("#trainedTotal").textContent = trained.length ? `${trained.length} 個，共 ${sum(trained)}` : "";
  $("#trainedTable tbody").innerHTML = trained.length
    ? trained.map((m) => `<tr><td><code>${esc(m.path)}</code>${m.kind === "temp" ? ' <span class="badge failed">暫存</span>' : warn(m)}</td>
        <td>${esc(m.config || "—")}</td><td>${m.base ? `<code>${esc(m.base)}</code>` : "—"}</td>
        <td>${fmtTime(m.finished || m.mtime)}</td><td>${sizeCell(m)}</td>
        <td><button class="link" data-del-model="${esc(m.path)}">刪除</button></td></tr>`).join("")
    : empty(6, "還沒有訓練好的模型");
}

$("#page-models").addEventListener("click", async (e) => {
  const btn = e.target.closest("[data-del-model]");
  if (!btn) return;
  const path = btn.dataset.delModel;
  const m = MODELS.find((x) => x.path === path);
  let msg = `確定要刪除 models/${path}？（${m ? fmtBytes(m.size) : ""}）\n這個動作無法復原。`;
  if (m && m.used_by && m.used_by.length) msg += `\n\n⚠️ 這些配置還在用它當底模：${m.used_by.join("、")}，刪掉後要重新下載才能訓練。`;
  if (!confirm(msg)) return;
  btn.disabled = true;
  try {
    const r = await api(`/api/models?path=${encodeURIComponent(path)}`, { method: "DELETE" });
    toast(`已刪除 ${path}，釋放 ${fmtBytes(r.freed)}`);
    await refreshLists();
  } catch (err) { toast(err.message, true); btn.disabled = false; }
});

$("#dlBtn").addEventListener("click", async () => {
  const repo = $("#dlRepo").value.trim();
  if (!repo) return toast("請輸入模型名稱，例如 Qwen/Qwen3-14B-Base", true);
  try {
    await api("/api/download", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ repo, token: $("#dlToken").value, resume: $("#dlResume").checked }) });
    $("#dlToken").value = "";
    refreshStatus();
    pollDownload();
  } catch (e) { toast(e.message, true); }
});
$("#dlRepo").addEventListener("keydown", (e) => { if (e.key === "Enter") $("#dlBtn").click(); });
$("#dlStop").addEventListener("click", async () => {
  try { await api("/api/download/stop", { method: "POST" }); } catch (e) { toast(e.message, true); }
});
async function pollDownload() {
  clearTimeout(dlTimer);
  let d;
  try { d = await api("/api/download"); } catch { return; }
  const running = d.status === "running";
  $("#dlPanel").hidden = !d.repo;
  $("#dlBtn").disabled = running;
  $("#dlStop").hidden = !running;
  if (d.repo) {
    const pct = d.total ? Math.min(100, (d.done / d.total) * 100) : d.status === "done" ? 100 : 0;
    $("#dlBar").style.width = pct + "%";
    const state = { running: "下載中", done: "完成", failed: "失敗", stopped: "已停止" }[d.status] || d.status;
    const speed = running && d.started ? d.done / Math.max(1, Date.now() / 1000 - d.started) : 0;
    $("#dlNums").innerHTML = [`<b>${esc(d.repo)}</b>`, `<span class="badge ${d.status === "failed" ? "failed" : d.status === "done" ? "done" : "running"}">${state}</span>`,
      `${fmtBytes(d.done)} / ${d.total ? fmtBytes(d.total) : "—"}（${pct.toFixed(1)}%）`,
      running && speed ? `約 ${fmtBytes(speed)}/s` : ""].filter(Boolean).map((x) => `<span>${x}</span>`).join("");
    const pre = $("#dlLog");
    pre.textContent = d.log || "";
    pre.scrollTop = pre.scrollHeight;
  }
  if (running) dlTimer = setTimeout(pollDownload, 1500);
  else if (d.status === "done") refreshLists();
  if (!running) refreshStatus();
}

// ---------------- 啟動 ----------------
(async function init() {
  await refreshStatus();
  await refreshLists();
  renderAll();
  let page = "config";
  try { page = localStorage.getItem("unsloth.page") || "config"; } catch { /* ignore */ }
  showPage(page);
  setInterval(refreshStatus, 5000);
  window.addEventListener("resize", () => { if (RUN.data && $("#page-train").classList.contains("active")) renderRun(); });
})();
