const GLOSSARY = window.GLOSSARY || [];

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function escapeRegExp(value) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

const aliasToEntry = new Map();
for (const entry of GLOSSARY) {
  for (const alias of [entry.term, ...(entry.aliases || [])]) {
    if (alias) aliasToEntry.set(alias.toLowerCase(), entry);
  }
}

const aliases = [...aliasToEntry.keys()].sort((a, b) => b.length - a.length);
let termRegex = null;
if (aliases.length) {
  termRegex = new RegExp(
    `(^|[^\\w-])(${aliases.map(escapeRegExp).join("|")})(?=$|[^\\w-])`,
    "gi"
  );
}

function makeTip(entry) {
  const tip = document.createElement("span");
  tip.className = "glossary-tip";
  tip.setAttribute("role", "tooltip");
  tip.innerHTML = `
    <b>${escapeHtml(entry.term)}</b>
    <span class="glossary-full">${escapeHtml(entry.full)}</span>
    <p>${escapeHtml(entry.description)}</p>
    <small><b>Когда:</b> ${escapeHtml(entry.when)}</small>
  `;
  return tip;
}

function positionTip(term, tip) {
  tip.style.left = "0";
  tip.style.right = "auto";
  tip.style.top = "calc(100% + 8px)";
  tip.style.bottom = "auto";
  const rect = term.getBoundingClientRect();
  const width = Math.min(320, window.innerWidth - 24);
  if (rect.left + width > window.innerWidth - 12) {
    tip.style.left = "auto";
    tip.style.right = "0";
  }
  if (rect.bottom + 190 > window.innerHeight) {
    tip.style.top = "auto";
    tip.style.bottom = "calc(100% + 8px)";
  }
}

function replaceTextNode(node, seen) {
  if (!termRegex) return;
  const text = node.nodeValue;
  if (!text || !text.trim()) return;

  const regex = new RegExp(termRegex.source, "gi");
  const fragment = document.createDocumentFragment();
  let last = 0;
  let changed = false;
  let match;

  while ((match = regex.exec(text)) !== null) {
    const prefix = match[1] || "";
    const term = match[2];
    const start = match.index + prefix.length;
    const end = start + term.length;
    if (start < last) {
      if (regex.lastIndex === match.index) regex.lastIndex += 1;
      continue;
    }
    if (start > last) {
      fragment.appendChild(document.createTextNode(text.slice(last, start)));
    }
    const entry = aliasToEntry.get(term.toLowerCase());
    if (!entry) {
      fragment.appendChild(document.createTextNode(text.slice(start, end)));
      last = end;
      continue;
    }
    const key = term.toLowerCase();
    if (seen.has(key)) {
      fragment.appendChild(document.createTextNode(text.slice(start, end)));
      last = end;
      continue;
    }
    seen.add(key);

    const span = document.createElement("span");
    span.className = "glossary-term";
    span.tabIndex = 0;
    span.dataset.term = entry.term;
    span.textContent = term;
    span.setAttribute(
      "aria-label",
      `${entry.term}: ${entry.full}. ${entry.description} Когда: ${entry.when}`
    );
    const tip = makeTip(entry);
    span.appendChild(tip);
    span.addEventListener("mouseenter", () => positionTip(span, tip));
    span.addEventListener("focus", () => positionTip(span, tip));
    span.addEventListener("click", (event) => { event.stopPropagation(); span.focus(); });
    fragment.appendChild(span);
    last = end;
    changed = true;

    if (regex.lastIndex === match.index) regex.lastIndex += 1;
  }

  if (!changed) return;
  if (last < text.length) {
    fragment.appendChild(document.createTextNode(text.slice(last)));
  }
  node.parentNode.replaceChild(fragment, node);
}

function acceptNode(node) {
  if (!node.nodeValue || !node.nodeValue.trim()) return NodeFilter.FILTER_REJECT;
  const parent = node.parentElement;
  if (!parent) return NodeFilter.FILTER_REJECT;
  if (parent.closest("code, pre, script, style, summary, button, .glossary-term, .badge, .tag")) {
    return NodeFilter.FILTER_REJECT;
  }
  if (parent.closest("a") && !parent.closest(".task-card h3")) {
    return NodeFilter.FILTER_REJECT;
  }
  return NodeFilter.FILTER_ACCEPT;
}

function initGlossary() {
  if (!termRegex) return;
  const roots = document.querySelectorAll(
    ".rich, .task-card p, .task-card h3, .task-head h1, .theory-card p, .theory-card h2, .dataset-role, .game-situation"
  );
  for (const root of roots) {
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
      acceptNode,
    });
    const nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    const seen = new Set();
    for (const node of nodes) replaceTextNode(node, seen);
  }
}

initGlossary();
