import { api, streamSSE, renderMarkdown, escapeHtml, getHealth, toast } from "/js/common.js";

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];

const LANGS = ["", "python", "javascript", "typescript", "java", "kotlin", "go", "rust", "c", "cpp", "csharp",
  "ruby", "php", "swift", "scala", "dart", "shell", "sql", "html", "css", "yaml", "json", "markdown", "text"];
const EXT_LANG = { py: "python", js: "javascript", jsx: "javascript", mjs: "javascript", ts: "typescript", tsx: "typescript",
  java: "java", kt: "kotlin", go: "go", rs: "rust", c: "c", h: "c", cpp: "cpp", cc: "cpp", hpp: "cpp", cs: "csharp",
  rb: "ruby", php: "php", swift: "swift", scala: "scala", dart: "dart", sh: "shell", sql: "sql", html: "html",
  css: "css", scss: "css", yml: "yaml", yaml: "yaml", json: "json", md: "markdown" };
const LANG_COLORS = { python: "#4b8bbe", javascript: "#f1e05a", typescript: "#3178c6", java: "#b07219", go: "#00add8",
  rust: "#dea584", c: "#8e9ab3", cpp: "#f34b7d", csharp: "#178600", ruby: "#cc342d", php: "#4f5d95", html: "#e34c26",
  css: "#663399", markdown: "#8f98b0", json: "#8f98b0", yaml: "#cb171e", shell: "#89e051", kotlin: "#a97bff" };
const IGNORED_DIRS = new Set(["node_modules", ".git", ".venv", "venv", "__pycache__", "dist", "build", "out", "target",
  ".next", ".idea", ".vscode", "coverage", "vendor", "bin", "obj", ".cache", ".mypy_cache", ".pytest_cache"]);
const LINE_H = 20, PAD_TOP = 12;

const state = {
  projects: [],
  project: null,
  files: [],
  currentPath: "",
  mode: "code",
  chat: [],
  reviewAbort: null,
  chatAbort: null,
  lastReview: null, // {code, path, kind}
};

/* ------------------------------------------------------------------ health / models */
async function loadHealth() {
  const h = await getHealth();
  const pill = $("#llm-status");
  const dot = pill.querySelector(".dot");
  const label = pill.querySelector(".lbl");
  if (!h.ollama) {
    dot.className = "dot bad";
    label.textContent = "Ollama offline";
    pill.title = h.error || "Start Ollama (ollama serve)";
  } else {
    dot.className = "dot " + (h.llm_available ? "ok" : "warn");
    label.textContent = h.embed_available ? "Ollama · hybrid RAG" : "Ollama · BM25 RAG";
    pill.title = h.ollama_url;
  }
  const sel = $("#model-select");
  const models = (h.models || []).filter((m) => !/embed|bge|minilm/i.test(m));
  if (h.llm_model && !models.includes(h.llm_model)) models.unshift(h.llm_model);
  const saved = localStorage.getItem("model");
  sel.innerHTML = models.map((m) => `<option>${escapeHtml(m)}</option>`).join("");
  sel.value = saved && models.includes(saved) ? saved : h.llm_model;
}

/* ------------------------------------------------------------------ projects */
async function loadProjects(selectId) {
  state.projects = await api("/api/projects");
  const sel = $("#project-select");
  sel.innerHTML = `<option value="">Scratch — no project</option>` +
    state.projects.map((p) => `<option value="${p.id}">${escapeHtml(p.name)}</option>`).join("");
  const want = selectId ?? localStorage.getItem("project") ?? "";
  sel.value = state.projects.some((p) => p.id === want) ? want : "";
  await selectProject(sel.value);
}

async function selectProject(id) {
  localStorage.setItem("project", id || "");
  state.project = state.projects.find((p) => p.id === id) || null;
  state.chat = [];
  renderChat();
  renderProjectMeta();
  await loadFiles();
  await loadHistory();
}

function renderCrumbs() {
  const p = state.project;
  $("#crumb-project").innerHTML = p
    ? `${escapeHtml(p.name)} <span class="badge">${p.file_count} files</span>`
    : `Scratch <span class="badge">no project</span>`;
  $("#crumb-file").textContent = state.currentPath || "";
  $("#crumb-file-sep").hidden = !state.currentPath;
}

function renderProjectMeta() {
  const p = state.project;
  renderCrumbs();
  $("#project-actions").hidden = !p;
  $("#save-btn").hidden = !p;
  if (!p) {
    $("#project-meta").innerHTML = `<span>Reviews run without repository context.</span>`;
    return;
  }
  $("#project-meta").innerHTML = `
    <span>${p.file_count} files</span><span>${p.chunk_count} chunks</span>
    <span>${p.embed_model ? "hybrid · " + escapeHtml(p.embed_model) : "BM25"}</span>
    ${p.source ? `<span class="src" title="${escapeHtml(p.source)}">${escapeHtml(p.source)}</span>` : ""}`;
}

async function refreshProject() {
  if (!state.project) return;
  const p = await api(`/api/projects/${state.project.id}`);
  Object.assign(state.project, p);
  renderProjectMeta();
}

/* ------------------------------------------------------------------ file tree */
async function loadFiles() {
  state.files = state.project ? await api(`/api/projects/${state.project.id}/files`) : [];
  renderTree();
}

function buildTree(files) {
  const root = { dirs: {}, files: [] };
  for (const f of files) {
    const parts = f.path.split("/");
    let node = root;
    for (const d of parts.slice(0, -1)) node = node.dirs[d] ||= { dirs: {}, files: [] };
    node.files.push(f);
  }
  return root;
}

function renderTree() {
  const filter = $("#tree-filter").value.trim().toLowerCase();
  const files = filter ? state.files.filter((f) => f.path.toLowerCase().includes(filter)) : state.files;
  const empty = $("#tree-empty");
  $("#tree-filter").hidden = !state.files.length;
  if (!state.project) {
    empty.innerHTML = `<b>Scratch mode</b><br>Create a project to index a repository and get context-aware reviews.`;
  } else if (!state.files.length) {
    empty.innerHTML = `<b>No files yet</b><br>Use <b>+ Add code</b> to import a repo, zip or folder.`;
  } else if (!files.length) {
    empty.textContent = "No matching files.";
  } else empty.textContent = "";

  const collapseDefault = files.length > 60 && !filter;
  const render = (node, depth) => {
    const dirs = Object.keys(node.dirs).sort();
    let html = "";
    for (const d of dirs) {
      html += `<li class="${collapseDefault && depth > 0 ? "collapsed" : ""}">
        <div class="node dir"><span class="tw">▾</span>${escapeHtml(d)}</div>
        <ul>${render(node.dirs[d], depth + 1)}</ul></li>`;
    }
    for (const f of node.files.sort((a, b) => a.path.localeCompare(b.path))) {
      const name = f.path.split("/").pop();
      const color = LANG_COLORS[f.language] || "#5d6680";
      html += `<li><div class="node file ${f.path === state.currentPath ? "active" : ""}" data-path="${escapeHtml(f.path)}" title="${escapeHtml(f.path)}">
        <span class="tw"></span><span class="fi" style="background:${color}"></span>${escapeHtml(name)}</div></li>`;
    }
    return html;
  };
  $("#tree").innerHTML = render(buildTree(files), 0);
}

$("#tree").addEventListener("click", (e) => {
  const node = e.target.closest(".node");
  if (!node) return;
  if (node.classList.contains("dir")) {
    const li = node.parentElement;
    li.classList.toggle("collapsed");
    node.querySelector(".tw").textContent = li.classList.contains("collapsed") ? "▸" : "▾";
  } else openFile(node.dataset.path);
});
$("#tree-filter").addEventListener("input", renderTree);

async function openFile(path, line, end) {
  if (!state.project) return;
  try {
    const f = await api(`/api/projects/${state.project.id}/file?path=${encodeURIComponent(path)}`);
    setMode("code");
    setEditor(f.content, f.path, f.language);
    if (line) highlightLines(+line, +(end || line));
  } catch (err) {
    toast(err.message, true);
  }
}

/* ------------------------------------------------------------------ editor */
const code = $("#code");
const gutter = $("#gutter");
const lineHl = $("#line-hl");
$("#lang-select").innerHTML = LANGS.map((l) => `<option value="${l}">${l || "auto"}</option>`).join("");

function updateGutter() {
  const n = code.value.split("\n").length;
  if (gutter._n !== n) {
    gutter.textContent = Array.from({ length: n }, (_, i) => i + 1).join("\n");
    gutter._n = n;
  }
  gutter.scrollTop = code.scrollTop;
  positionHl();
}

function setEditor(content, path = "", language = "") {
  code.value = content;
  code.scrollTop = 0;
  $("#path-input").value = path;
  $("#lang-select").value = LANGS.includes(language) ? language : "";
  state.currentPath = path;
  renderCrumbs();
  lineHl.style.display = "none";
  updateGutter();
  $$(".tree .node.file").forEach((n) => n.classList.toggle("active", n.dataset.path === path));
}

function positionHl() {
  if (lineHl._line == null) return;
  lineHl.style.top = PAD_TOP + (lineHl._line - 1) * LINE_H - code.scrollTop + "px";
  lineHl.style.height = (lineHl._end - lineHl._line + 1) * LINE_H + "px";
}

function highlightLines(line, end) {
  const lines = code.value.split("\n");
  if (line < 1 || line > lines.length) return;
  end = Math.min(Math.max(end, line), lines.length);
  lineHl._line = line;
  lineHl._end = end;
  lineHl.style.display = "block";
  code.scrollTop = Math.max(0, (line - 4) * LINE_H);
  const start = lines.slice(0, line - 1).reduce((a, l) => a + l.length + 1, 0);
  code.focus({ preventScroll: true });
  code.setSelectionRange(start, start);
  updateGutter();
}

code.addEventListener("input", () => { lineHl.style.display = "none"; lineHl._line = null; updateGutter(); });
code.addEventListener("scroll", () => { gutter.scrollTop = code.scrollTop; positionHl(); });
code.addEventListener("keydown", (e) => {
  if (e.key === "Tab" && !e.shiftKey) {
    e.preventDefault();
    const { selectionStart: s, selectionEnd: t } = code;
    code.setRangeText("    ", s, t, "end");
    updateGutter();
  } else if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    runReview();
  }
});
$("#path-input").addEventListener("change", () => {
  const ext = $("#path-input").value.split(".").pop().toLowerCase();
  if (EXT_LANG[ext] && !$("#lang-select").value) $("#lang-select").value = EXT_LANG[ext];
});
$("#clear-btn").addEventListener("click", () => setEditor(""));

function setMode(mode) {
  state.mode = mode;
  $$("#mode-toggle button").forEach((b) => b.classList.toggle("on", b.dataset.mode === mode));
  $("#review-btn").textContent = mode === "diff" ? "Review diff" : "Review code";
  code.placeholder = mode === "diff"
    ? "Paste a unified diff here (e.g. the output of `git diff` or `git show`)…"
    : "Paste code here, pick a file from the project, or switch to Diff and paste the output of `git diff`…";
}
$("#mode-toggle").addEventListener("click", (e) => { if (e.target.dataset.mode) setMode(e.target.dataset.mode); });
$("#focus-chips").addEventListener("click", (e) => { if (e.target.dataset.focus) e.target.classList.toggle("on"); });

$("#save-btn").addEventListener("click", async () => {
  const path = $("#path-input").value.trim();
  if (!state.project) return;
  if (!path) return toast("Enter a file path first, e.g. src/utils.py", true);
  if (!code.value.trim()) return toast("Nothing to save", true);
  try {
    await api(`/api/projects/${state.project.id}/file`, { method: "PUT", json: { path, content: code.value } });
    state.currentPath = path;
    await Promise.all([loadFiles(), refreshProject()]);
    toast(`Saved and indexed ${path}`);
  } catch (err) { toast(err.message, true); }
});

/* ------------------------------------------------------------------ tabs */
function showTab(name) {
  $$("#tabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === name));
  $$(".tab-body").forEach((t) => t.classList.toggle("on", t.id === "tab-" + name));
}
$("#tabs").addEventListener("click", (e) => {
  if (!e.target.dataset.tab) return;
  showTab(e.target.dataset.tab);
  if (e.target.dataset.tab === "history") loadHistory();
});

/* ------------------------------------------------------------------ result rendering */
function sourcesHtml(sources) {
  if (!sources || !sources.length) {
    return state.project ? `<div class="sources"><span class="label">No related context found</span></div>` : "";
  }
  return `<div class="sources"><span class="label">Retrieved context (${sources.length})</span>${sources.map((s) =>
    `<span class="src-chip lineref" data-path="${escapeHtml(s.path)}" data-line="${s.start_line}" data-end="${s.end_line}"
      title="${escapeHtml(s.path)}:${s.start_line}-${s.end_line}${s.symbol ? " · " + escapeHtml(s.symbol) : ""}">
      ${escapeHtml(s.path.split("/").slice(-2).join("/"))}:${s.start_line}-${s.end_line}</span>`).join("")}</div>`;
}

function makeStreamView(container) {
  container.innerHTML = `
    <div class="src-slot"></div>
    <details class="thinking" hidden><summary>Model reasoning</summary><pre></pre></details>
    <div class="status"><span class="spinner"></span><span>Retrieving context…</span></div>
    <div class="md"></div>`;
  const view = {
    md: container.querySelector(".md"),
    status: container.querySelector(".status"),
    think: container.querySelector(".thinking"),
    text: "",
    thinking: "",
    _raf: 0,
    sources(s) { container.querySelector(".src-slot").innerHTML = sourcesHtml(s); view.setStatus("Waiting for the model…"); },
    setStatus(t) { view.status.querySelector("span:last-child").textContent = t; },
    thinkingToken(t) {
      view.thinking += t;
      view.think.hidden = false;
      view.think.querySelector("pre").textContent = view.thinking;
      view.setStatus("Thinking…");
    },
    token(t) {
      view.text += t;
      view.setStatus("Writing…");
      if (!view._raf) view._raf = requestAnimationFrame(() => { view._raf = 0; view.render(true); });
    },
    render(streaming) { view.md.innerHTML = renderMarkdown(view.text); view.md.classList.toggle("cursor", !!streaming); },
    finish() { cancelAnimationFrame(view._raf); view._raf = 0; view.render(false); view.status.remove(); },
    error(msg) {
      view.finish();
      container.insertAdjacentHTML("beforeend", `<div class="error-box">${escapeHtml(msg)}</div>`);
    },
  };
  return view;
}

async function onLineRef(e) {
  const ref = e.target.closest(".lineref");
  if (!ref) return;
  const { path, line, end } = ref.dataset;
  if (path) {
    if (state.project && state.files.some((f) => f.path === path)) openFile(path, line, end);
    else toast(`${path} is not in this project`, true);
  } else if (state.mode === "code") {
    highlightLines(+line, +end);
  }
}
$("#review-out").addEventListener("click", onLineRef);
$("#chat-log").addEventListener("click", onLineRef);

/* ------------------------------------------------------------------ review */
async function runReview() {
  if (state.reviewAbort) { state.reviewAbort.abort(); return; }
  const text = code.value;
  if (!text.trim()) return toast("Paste some code or open a file first", true);
  const path = $("#path-input").value.trim();
  const focus = $$("#focus-chips .chip.on").map((c) => c.dataset.focus);
  let language = $("#lang-select").value;
  if (!language) language = EXT_LANG[path.split(".").pop().toLowerCase()] || "";

  showTab("review");
  $("#review-placeholder").hidden = true;
  const out = $("#review-out");
  out.hidden = false;
  const view = makeStreamView(out);
  const btn = $("#review-btn");
  btn.textContent = "Stop";
  state.reviewAbort = new AbortController();
  state.lastReview = { code: text, path, kind: state.mode };

  try {
    await streamSSE("/api/review", {
      project_id: state.project?.id || null,
      code: text, kind: state.mode, path, language, focus,
      instructions: $("#instructions").value,
      model: $("#model-select").value || null,
      think: $("#think-toggle").checked,
    }, {
      sources: (s) => view.sources(s),
      thinking: (t) => view.thinkingToken(t),
      token: (t) => view.token(t),
      error: (m) => { throw new Error(m); },
      done: () => {},
    }, state.reviewAbort.signal);
    view.finish();
  } catch (err) {
    if (err.name === "AbortError") { view.finish(); view.md.insertAdjacentHTML("beforeend", `<p><em>Stopped.</em></p>`); }
    else view.error(err.message);
  } finally {
    state.reviewAbort = null;
    setMode(state.mode);
  }
}
$("#review-btn").addEventListener("click", runReview);

/* ------------------------------------------------------------------ chat */
function renderChat() {
  const log = $("#chat-log");
  log.innerHTML = "";
  if (!state.chat.length) {
    log.innerHTML = `<div class="placeholder"><div class="big">❝</div><h3>Ask about your code</h3>
      <p>${state.project ? `Questions are answered using code retrieved from <b>${escapeHtml(state.project.name)}</b>.`
        : "Select or create a project so answers can be grounded in your repository."}</p></div>`;
    return;
  }
  for (const m of state.chat) {
    const div = document.createElement("div");
    div.className = "msg " + m.role;
    if (m.role === "user") div.textContent = m.content;
    else div.innerHTML = sourcesHtml(m.sources) + `<div class="md">${renderMarkdown(m.content)}</div>`;
    log.appendChild(div);
  }
  log.scrollTop = log.scrollHeight;
}

async function sendChat() {
  if (state.chatAbort) { state.chatAbort.abort(); return; }
  const input = $("#chat-input");
  const q = input.value.trim();
  if (!q) return;
  input.value = "";
  state.chat.push({ role: "user", content: q });
  renderChat();

  const log = $("#chat-log");
  const holder = document.createElement("div");
  holder.className = "msg assistant";
  log.appendChild(holder);
  const view = makeStreamView(holder);
  let sources = [];
  const btn = $("#chat-send");
  btn.textContent = "Stop";
  state.chatAbort = new AbortController();
  const scroll = () => { log.scrollTop = log.scrollHeight; };

  try {
    await streamSSE("/api/chat", {
      project_id: state.project?.id || null,
      messages: state.chat.map(({ role, content }) => ({ role, content })),
      model: $("#model-select").value || null,
      think: $("#think-toggle").checked,
    }, {
      sources: (s) => { sources = s; view.sources(s); scroll(); },
      thinking: (t) => view.thinkingToken(t),
      token: (t) => { view.token(t); scroll(); },
      error: (m) => { throw new Error(m); },
    }, state.chatAbort.signal);
    view.finish();
    state.chat.push({ role: "assistant", content: view.text, sources });
  } catch (err) {
    if (err.name === "AbortError") {
      view.finish();
      if (view.text) state.chat.push({ role: "assistant", content: view.text, sources });
    } else {
      view.error(err.message);
      state.chat.pop();
    }
  } finally {
    state.chatAbort = null;
    btn.textContent = "Send";
    scroll();
  }
}
$("#chat-send").addEventListener("click", sendChat);
$("#chat-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendChat(); }
});

/* ------------------------------------------------------------------ history */
async function loadHistory() {
  const list = $("#history-list");
  try {
    const q = state.project ? `?project_id=${state.project.id}` : "";
    const items = await api(`/api/reviews${q}`);
    if (!items.length) {
      list.innerHTML = `<div class="placeholder"><div class="big">⟲</div><h3>No reviews yet</h3><p>Completed reviews for this project are saved here.</p></div>`;
      return;
    }
    list.innerHTML = items.map((r) => `
      <div class="history-item" data-id="${r.id}">
        <span class="t">${r.kind === "diff" ? "± " : ""}${escapeHtml(r.path || "untitled")}</span>
        <span class="d">${new Date(r.created_at).toLocaleString()}</span>
        <span class="p">${escapeHtml((r.preview || "").replace(/[#*`]/g, "").replace(/\s+/g, " ").slice(0, 140))}</span>
      </div>`).join("");
  } catch (err) {
    list.innerHTML = `<div class="pad"><div class="error-box">${escapeHtml(err.message)}</div></div>`;
  }
}

$("#history-list").addEventListener("click", async (e) => {
  const item = e.target.closest(".history-item");
  if (!item) return;
  try {
    const r = await api(`/api/reviews/${item.dataset.id}`);
    setMode(r.kind);
    setEditor(r.request, r.path, EXT_LANG[(r.path || "").split(".").pop().toLowerCase()] || "");
    showTab("review");
    $("#review-placeholder").hidden = true;
    const out = $("#review-out");
    out.hidden = false;
    out.innerHTML = sourcesHtml(r.sources) +
      `<div class="status" style="margin-bottom:8px">${escapeHtml(r.model)} · ${new Date(r.created_at).toLocaleString()}</div>` +
      `<div class="md">${renderMarkdown(r.response)}</div>`;
  } catch (err) { toast(err.message, true); }
});

/* ------------------------------------------------------------------ project modal */
const modal = { mode: "new", src: "git", zip: null, folderFiles: [] };

function openModal(mode) {
  modal.mode = mode;
  modal.zip = null;
  modal.folderFiles = [];
  $("#modal-title").textContent = mode === "new" ? "New project" : `Add code to ${state.project.name}`;
  $("#modal-hint").textContent = mode === "new"
    ? "Index a codebase so reviews can use it as context."
    : "Files with the same path are replaced and re-indexed.";
  $("#name-field").hidden = mode !== "new";
  $('#src-tabs [data-src="none"]').hidden = mode !== "new";
  $("#modal-ok").textContent = mode === "new" ? "Create" : "Import";
  $("#zip-name").textContent = "";
  $("#folder-name").textContent = "node_modules, .git, build outputs and binaries are skipped";
  $("#modal-msg").textContent = "";
  $("#project-name").value = "";
  $("#project-name").placeholder = "my-service";
  $("#repo-url").value = "";
  $("#repo-branch").value = "";
  setSrc("git");
  $("#modal").classList.add("on");
  (mode === "new" ? $("#project-name") : $("#repo-url")).focus();
}
function closeModal() { if (!modal.busy) $("#modal").classList.remove("on"); }

function setSrc(src) {
  modal.src = src;
  $$("#src-tabs button").forEach((b) => b.classList.toggle("on", b.dataset.src === src));
  $$("[data-pane]").forEach((p) => (p.hidden = p.dataset.pane !== src));
}
$("#src-tabs").addEventListener("click", (e) => { if (e.target.dataset.src) setSrc(e.target.dataset.src); });
$("#new-project-btn").addEventListener("click", () => openModal("new"));
$("#add-source-btn").addEventListener("click", () => openModal("add"));
$("#modal-cancel").addEventListener("click", closeModal);
$("#modal").addEventListener("click", (e) => { if (e.target.id === "modal") closeModal(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeModal(); });

$("#repo-url").addEventListener("input", () => {
  const m = $("#repo-url").value.match(/github\.com\/[^/]+\/([^/#?]+)/);
  if (m && !$("#project-name").value) $("#project-name").placeholder = m[1].replace(/\.git$/, "");
});

$("#zip-drop").addEventListener("click", () => $("#zip-input").click());
$("#zip-input").addEventListener("change", (e) => setZip(e.target.files[0]));
function setZip(f) {
  if (!f) return;
  modal.zip = f;
  $("#zip-name").textContent = `${f.name} · ${(f.size / 1024 / 1024).toFixed(1)} MB`;
  if (!$("#project-name").value) $("#project-name").placeholder = f.name.replace(/\.zip$/i, "");
}
for (const ev of ["dragover", "dragleave", "drop"]) {
  $("#zip-drop").addEventListener(ev, (e) => {
    e.preventDefault();
    $("#zip-drop").classList.toggle("over", ev === "dragover");
    if (ev === "drop") setZip(e.dataTransfer.files[0]);
  });
}
$("#folder-drop").addEventListener("click", () => $("#folder-input").click());
$("#folder-input").addEventListener("change", (e) => {
  const all = [...e.target.files];
  modal.folderFiles = all.filter((f) => {
    const parts = (f.webkitRelativePath || f.name).split("/");
    return !parts.slice(0, -1).some((p) => IGNORED_DIRS.has(p)) && f.size < 300_000;
  }).slice(0, 3000);
  const root = (all[0]?.webkitRelativePath || "").split("/")[0];
  $("#folder-name").textContent = `${root || "folder"} · ${modal.folderFiles.length} files selected (of ${all.length})`;
  if (!$("#project-name").value && root) $("#project-name").placeholder = root;
});

$("#modal-ok").addEventListener("click", async () => {
  if (modal.busy) return;
  const msg = $("#modal-msg");
  const placeholder = $("#project-name").placeholder;
  const name = $("#project-name").value.trim() || (placeholder !== "my-service" ? placeholder : "");
  if (modal.mode === "new" && !name) return (msg.textContent = "Enter a project name.");
  if (modal.src === "git" && !/^https:\/\//.test($("#repo-url").value.trim())) return (msg.textContent = "Enter an https:// repository URL.");
  if (modal.src === "zip" && !modal.zip) return (msg.textContent = "Choose a .zip file.");
  if (modal.src === "folder" && !modal.folderFiles.length) return (msg.textContent = "Choose a folder with source files.");

  modal.busy = true;
  const ok = $("#modal-ok");
  ok.disabled = true;
  let project = state.project;
  try {
    if (modal.mode === "new") {
      msg.innerHTML = `<span class="spinner"></span> Creating project…`;
      project = await api("/api/projects", { method: "POST", json: { name } });
    }
    let result = null;
    const base = `/api/projects/${project.id}`;
    if (modal.src === "git") {
      msg.innerHTML = `<span class="spinner"></span> Cloning and indexing… this can take a minute.`;
      result = await api(`${base}/clone`, { method: "POST", json: { url: $("#repo-url").value.trim(), branch: $("#repo-branch").value.trim() || null } });
    } else if (modal.src === "zip") {
      msg.innerHTML = `<span class="spinner"></span> Uploading and indexing…`;
      const fd = new FormData();
      fd.append("files", modal.zip, modal.zip.name);
      result = await api(`${base}/upload`, { method: "POST", body: fd });
    } else if (modal.src === "folder") {
      msg.innerHTML = `<span class="spinner"></span> Uploading ${modal.folderFiles.length} files and indexing…`;
      const fd = new FormData();
      for (const f of modal.folderFiles) {
        fd.append("files", f, f.name);
        fd.append("paths", f.webkitRelativePath || f.name);
      }
      result = await api(`${base}/upload`, { method: "POST", body: fd });
    }
    modal.busy = false;
    closeModal();
    await loadProjects(project.id);
    if (result) toast(`Indexed ${result.files} files into ${result.chunks} chunks${result.skipped ? ` (${result.skipped} skipped)` : ""}`);
  } catch (err) {
    msg.textContent = err.message;
    if (modal.mode === "new" && project) {
      // keep the empty project so the user can retry via "Add code"
      await loadProjects(project.id);
      modal.mode = "add";
      $("#name-field").hidden = true;
      $("#modal-title").textContent = `Add code to ${project.name}`;
      $("#modal-ok").textContent = "Retry import";
    }
  } finally {
    modal.busy = false;
    ok.disabled = false;
  }
});

$("#delete-project-btn").addEventListener("click", async () => {
  const p = state.project;
  if (!p || !confirm(`Delete project "${p.name}" and its review history?`)) return;
  try {
    await api(`/api/projects/${p.id}`, { method: "DELETE" });
    toast(`Deleted ${p.name}`);
    await loadProjects("");
  } catch (err) { toast(err.message, true); }
});

/* ------------------------------------------------------------------ init */
$("#project-select").addEventListener("change", (e) => selectProject(e.target.value));
$("#model-select").addEventListener("change", (e) => localStorage.setItem("model", e.target.value));
$("#think-toggle").checked = localStorage.getItem("think") === "1";
$("#think-toggle").addEventListener("change", (e) => localStorage.setItem("think", e.target.checked ? "1" : "0"));

updateGutter();
loadHealth();
loadProjects().catch((err) => toast(err.message, true));
