const STAGES = window.LIFECYCLE_STAGES || [];
const STORAGE_KEY = "classical-ml-lab.lifecycle-game-v1";
const root = document.getElementById("game-root");
const stepLabel = document.getElementById("game-step");
const statusLabel = document.getElementById("game-status");
const progressBar = document.getElementById("game-progress");
const resetButton = document.getElementById("game-reset");

let state = loadState();

function loadState() {
  try {
    const parsed = JSON.parse(window.localStorage.getItem(STORAGE_KEY) || "{}");
    const index = Number.isInteger(parsed.index) ? parsed.index : 0;
    return { index: Math.max(0, Math.min(index, STAGES.length)) };
  } catch (error) {
    return { index: 0 };
  }
}

function saveState() {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  } catch (error) {
    // игра продолжает работать без localStorage
  }
}

function updateChrome() {
  const total = STAGES.length;
  const current = Math.min(state.index + 1, total);
  stepLabel.textContent = `${current} / ${total}`;
  statusLabel.textContent = state.index >= total ? "пройдено" : "шаг";
  progressBar.style.width = `${Math.round((Math.min(state.index, total) / total) * 100)}%`;
}

function render() {
  updateChrome();
  if (!root) return;
  if (state.index >= STAGES.length) {
    renderFinale();
    return;
  }
  const stage = STAGES[state.index];
  const metrics = stage.metrics
    .map(([label, value]) => `<div class="game-metric"><span>${label}</span><b>${value}</b></div>`)
    .join("");
  const choices = stage.choices
    .map(
      (choice, index) =>
        `<button class="game-choice" type="button" data-choice="${index}">${choice.text}</button>`
    )
    .join("");

  root.innerHTML = `
    <article class="game-card">
      <div class="game-meta">
        <span class="eyebrow">${stage.kicker}</span>
        <span class="game-stage-links">
          <a class="link" href="/jupyter/${stage.task}" target="_blank" rel="noopener">Ноутбук шага →</a>
          <span class="game-stage-id">${state.index + 1} / ${STAGES.length}</span>
        </span>
      </div>
      <h2>${stage.title}</h2>
      <div class="game-situation">${stage.situation}</div>
      <div class="game-metrics">${metrics}</div>
      <p class="game-question">Что делаете?</p>
      <div class="game-choices" id="game-choices">${choices}</div>
      <div id="game-feedback" class="game-feedback" hidden></div>
      <div class="game-actions" id="game-actions"></div>
    </article>
  `;

  root.querySelectorAll("[data-choice]").forEach((button) => {
    button.addEventListener("click", () => choose(stage, Number(button.dataset.choice)));
  });
}

function choose(stage, choiceIndex) {
  const choice = stage.choices[choiceIndex];
  const feedback = document.getElementById("game-feedback");
  const actions = document.getElementById("game-actions");
  const buttons = [...document.querySelectorAll("[data-choice]")];

  if (!choice) return;
  if (!choice.correct) {
    buttons[choiceIndex].classList.add("wrong");
    buttons[choiceIndex].disabled = true;
    feedback.hidden = false;
    feedback.className = "game-feedback wrong";
    feedback.innerHTML = `<b>Не сработает.</b> ${choice.feedback}`;
    return;
  }

  buttons.forEach((button, index) => {
    button.disabled = true;
    if (index === choiceIndex) button.classList.add("correct");
  });
  feedback.hidden = false;
  feedback.className = "game-feedback correct";
  feedback.innerHTML = `<b>Верно.</b> ${choice.feedback}`;

  const isLast = state.index === STAGES.length - 1;
  actions.innerHTML = `
    <button class="btn btn-primary" id="game-next" type="button">
      ${isLast ? "Показать итог →" : "Дальше →"}
    </button>
    <a class="btn" href="/jupyter/${stage.task}" target="_blank" rel="noopener">Ноутбук ${stage.task}</a>
    <a class="btn" href="/tasks/${stage.task}">Разобрать задачу ${stage.task}</a>
  `;
  document.getElementById("game-next").addEventListener("click", () => {
    state.index += 1;
    saveState();
    render();
  });
}

function renderFinale() {
  const recap = STAGES.map(
    (stage) =>
      `<li><b>${stage.kicker}</b> — ${stage.title} · <a href="/jupyter/${stage.task}" target="_blank" rel="noopener">ноутбук</a></li>`
  ).join("");
  root.innerHTML = `
    <article class="game-card game-finale">
      <span class="eyebrow">игра пройдена</span>
      <h2>Вы провели модель через весь цикл</h2>
      <p>
        Теперь у вас есть карта решений: gate → shadow → canary → A/B →
        drift → retrain/rollback. Те же шаги разобраны в шести задачах M5.
      </p>
      <ul class="game-recap">${recap}</ul>
      <div class="game-actions">
        <a class="btn btn-primary" href="/tasks?module=m5">Задачи M5 →</a>
        <a class="btn" href="/theory/m5">Теория M5</a>
        <a class="btn" href="/jupyter" target="_blank" rel="noopener">Все ноутбуки</a>
        <button class="btn" id="game-again" type="button">Пройти заново</button>
      </div>
    </article>
  `;
  document.getElementById("game-again").addEventListener("click", reset);
}

function reset() {
  state = { index: 0 };
  saveState();
  render();
}

resetButton.addEventListener("click", () => {
  if (window.confirm("Начать игру заново? Прогресс игры сбросится.")) reset();
});

render();
