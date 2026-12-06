const FILTER_STORAGE_KEY = "classical-ml-lab.task-filters-v1";
const FILTER_VALUES = {
  module: ["all", "m1", "m2", "m3", "m4"],
  level: ["all", "basic", "medium", "hard"],
  status: ["all", "unsolved", "solved"],
};
const filterState = { module: "all", level: "all", status: "all", query: "" };

function loadFilterState() {
  try {
    const stored = JSON.parse(window.localStorage.getItem(FILTER_STORAGE_KEY) || "{}");
    for (const type of Object.keys(FILTER_VALUES)) {
      if (FILTER_VALUES[type].includes(stored[type])) filterState[type] = stored[type];
    }
    if (typeof stored.query === "string") filterState.query = stored.query;
  } catch (error) {
    // localStorage может быть недоступен — работаем со значениями по умолчанию.
  }
}

function saveFilterState() {
  try {
    window.localStorage.setItem(FILTER_STORAGE_KEY, JSON.stringify(filterState));
  } catch (error) {
    // приватный режим: фильтры всё равно работают на текущей странице.
  }
}

function applyUrlPreset() {
  const params = new URLSearchParams(window.location.search);
  const module = params.get("module");
  const level = params.get("level");
  if (FILTER_VALUES.module.includes(module) && module !== "all") filterState.module = module;
  if (FILTER_VALUES.level.includes(level) && level !== "all") filterState.level = level;
}

function syncFilterButtons() {
  document.querySelectorAll("[data-filter]").forEach((button) => {
    const type = button.dataset.filter;
    button.classList.toggle("active", button.dataset.value === filterState[type]);
  });
  const search = document.getElementById("task-search");
  if (search && search.value !== filterState.query) search.value = filterState.query;
}

function applyFilters() {
  const cards = Array.from(document.querySelectorAll(".task-card"));
  if (!cards.length) return;
  let visible = 0;
  for (const card of cards) {
    const moduleOk = filterState.module === "all" || card.dataset.module === filterState.module;
    const levelOk = filterState.level === "all" || card.dataset.level === filterState.level;
    let statusOk = true;
    if (filterState.status === "solved") statusOk = card.dataset.solved === "1";
    if (filterState.status === "unsolved") statusOk = card.dataset.solved === "0";
    const query = filterState.query.trim().toLowerCase();
    const queryOk = !query || (card.dataset.search || "").includes(query);
    const show = moduleOk && levelOk && statusOk && queryOk;
    card.hidden = !show;
    if (show) visible += 1;
  }
  const empty = document.getElementById("task-empty");
  if (empty) empty.hidden = visible > 0;
}

function initFilters() {
  if (!document.getElementById("task-grid")) return;
  loadFilterState();
  applyUrlPreset();
  syncFilterButtons();
  applyFilters();
  saveFilterState();

  document.querySelectorAll("[data-filter]").forEach((button) => {
    button.addEventListener("click", () => {
      filterState[button.dataset.filter] = button.dataset.value;
      syncFilterButtons();
      applyFilters();
      saveFilterState();
    });
  });

  const search = document.getElementById("task-search");
  if (search) {
    search.addEventListener("input", () => {
      filterState.query = search.value;
      applyFilters();
      saveFilterState();
    });
  }
}

function fallbackCopy(text) {
  const area = document.createElement("textarea");
  area.value = text;
  area.setAttribute("readonly", "");
  area.style.position = "fixed";
  area.style.opacity = "0";
  document.body.appendChild(area);
  area.select();
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } catch (error) {
    ok = false;
  }
  document.body.removeChild(area);
  return ok;
}

async function copyCode(text) {
  if (navigator.clipboard && window.isSecureContext) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch (error) {
      // переходим к execCommand
    }
  }
  return fallbackCopy(text);
}

function addCopyButtons() {
  document.querySelectorAll("pre").forEach((pre) => {
    if (pre.dataset.copyReady) return;
    const code = pre.querySelector("code");
    if (!code) return;
    pre.dataset.copyReady = "1";

    const button = document.createElement("button");
    button.type = "button";
    button.className = "copy-btn";
    button.textContent = "Копировать";
    button.setAttribute("aria-label", "Скопировать код");
    button.addEventListener("click", async (event) => {
      event.preventDefault();
      event.stopPropagation();
      const ok = await copyCode(code.innerText);
      button.textContent = ok ? "Скопировано" : "Не удалось";
      button.classList.toggle("copied", ok);
      window.setTimeout(() => {
        button.textContent = "Копировать";
        button.classList.remove("copied");
      }, 1600);
    });

    const wrapper = document.createElement("div");
    wrapper.className = "code-wrap";
    pre.parentNode.insertBefore(wrapper, pre);
    wrapper.appendChild(pre);
    wrapper.appendChild(button);
  });
}

function initSolveButton() {
  const button = document.getElementById("solve-btn");
  if (!button) return;
  button.addEventListener("click", async () => {
    const solved = button.dataset.solved !== "true";
    button.disabled = true;
    try {
      const response = await fetch(`/api/tasks/${button.dataset.taskId}/solved`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ solved }),
      });
      if (!response.ok) throw new Error("HTTP " + response.status);
      window.location.reload();
    } catch (error) {
      button.disabled = false;
      window.alert("Не удалось сохранить прогресс: " + error.message);
    }
  });
}

initFilters();
initSolveButton();
addCopyButtons();
