import { Chess } from "https://cdn.jsdelivr.net/npm/chess.js@1.4.0/+esm";
import { Board } from "./board.js";
import { Clone, chooseMove } from "./clone.js";
import { drawLearningCurve } from "./results.js";

const $ = (id) => document.getElementById(id);
const MIN_THINK_MS = 450; // so the clone's reply doesn't appear instantly

const state = {
  game: new Chess(),
  clone: null,
  you: "w",
  generation: 0, // bumps on new game / take back, so stale model results are ignored
  yourPredictions: null, // what the clone expected on your turn
};

const board = new Board($("board"), { onMove: playerMove });

function settings() {
  return {
    mode: $("mode").value,
    cloneRating: clampRating($("clone-rating").value),
    yourRating: clampRating($("your-rating").value),
  };
}

function clampRating(v) {
  const n = Number(v);
  return Number.isFinite(n) ? Math.min(3000, Math.max(100, Math.round(n))) : 1300;
}

async function init() {
  drawLearningCurve($("curve"));
  board.render(state.game);
  wireControls();
  try {
    state.clone = await Clone.load("model", (got, total) => {
      const mb = (x) => (x / 1e6).toFixed(1);
      $("load-text").textContent = total ? `Loading the clone… ${mb(got)} / ${mb(total)} MB` : `Loading the clone… ${mb(got)} MB`;
      if (total) $("load-bar").style.width = `${(100 * got) / total}%`;
    });
    $("loading").hidden = true;
    newGame();
  } catch (err) {
    console.error(err);
    $("load-text").textContent = `The model failed to load: ${err.message}`;
    $("loading").classList.add("error");
  }
}

function wireControls() {
  $("new-game").addEventListener("click", newGame);
  $("undo").addEventListener("click", takeBack);
  $("flip").addEventListener("click", () => {
    board.orientation = board.orientation === "w" ? "b" : "w";
    board.render(state.game);
  });
}

function newGame() {
  if (!state.clone) return;
  state.generation++;
  state.game = new Chess();
  const side = $("side").value;
  state.you = side === "random" ? (Math.random() < 0.5 ? "w" : "b") : side;
  board.orientation = state.you;
  board.lastMove = null;
  board.selected = null;
  $("verdict").textContent = "";
  renderMoves();
  next();
}

function takeBack() {
  if (!state.clone || state.game.history().length === 0) return;
  state.generation++;
  state.game.undo();
  if (state.game.turn() !== state.you && state.game.history().length) state.game.undo();
  const last = state.game.history({ verbose: true }).at(-1);
  board.lastMove = last ? { from: last.from, to: last.to } : null;
  board.selected = null;
  $("verdict").textContent = "";
  renderMoves();
  next();
}

// Decide whose turn it is and act.
function next() {
  board.render(state.game);
  if (state.game.isGameOver()) return gameOver();
  if (state.game.turn() === state.you) yourTurn();
  else cloneTurn();
}

async function yourTurn() {
  const gen = state.generation;
  const ply = state.game.history().length;
  board.interactive = true;
  setStatus("Your move");
  const { cloneRating, yourRating } = settings();
  const preds = await state.clone.predict(state.game, cloneRating, yourRating);
  if (gen !== state.generation || ply !== state.game.history().length) return; // you already moved
  state.yourPredictions = preds;
  showThoughts("If Beni were playing your side, the clone predicts:", preds, null);
}

async function cloneTurn() {
  const gen = state.generation;
  board.interactive = false;
  setStatus("The clone is thinking…");
  const started = performance.now();
  const { mode, cloneRating, yourRating } = settings();
  const preds = await state.clone.predict(state.game, cloneRating, yourRating);
  const choice = chooseMove(preds, mode);
  await new Promise((r) => setTimeout(r, Math.max(0, MIN_THINK_MS - (performance.now() - started))));
  if (gen !== state.generation) return;

  const move = state.game.move({ from: choice.uci.slice(0, 2), to: choice.uci.slice(2, 4), promotion: choice.uci[4] });
  board.lastMove = { from: move.from, to: move.to };
  renderMoves();
  showThoughts(`The clone played ${move.san}. Its top choices were:`, preds, choice.uci);
  next();
}

function playerMove({ from, to, promotion }) {
  const move = state.game.move({ from, to, promotion });
  board.lastMove = { from: move.from, to: move.to };
  board.interactive = false;

  const preds = state.yourPredictions ?? [];
  const rank = preds.findIndex((p) => p.uci === move.from + move.to + (move.promotion ?? "")) + 1;
  const prob = rank ? preds[rank - 1].prob : 0;
  $("verdict").textContent = !rank
    ? "" // moved before the prediction finished
    : rank === 1
      ? `You played ${move.san}: exactly what Beni's clone predicted (${pct(prob)}).`
      : `You played ${move.san}. Beni's clone gave it ${pct(prob)} (its #${rank} choice).`;
  state.yourPredictions = null;
  renderMoves();
  next();
}

function gameOver() {
  board.interactive = false;
  const g = state.game;
  let text = "Draw";
  if (g.isCheckmate()) text = g.turn() === state.you ? "Checkmate. The clone wins." : "Checkmate. You win!";
  else if (g.isStalemate()) text = "Draw by stalemate";
  else if (g.isThreefoldRepetition()) text = "Draw by threefold repetition";
  else if (g.isInsufficientMaterial()) text = "Draw by insufficient material";
  else if (g.isDraw()) text = "Draw by the 50-move rule";
  setStatus(text);
}

function setStatus(text) {
  $("status").textContent = text;
}

function showThoughts(title, preds, chosen) {
  $("thoughts-title").textContent = title;
  $("thoughts").innerHTML = preds
    .slice(0, 5)
    .map(
      (p) => `<li class="${p.uci === chosen ? "chosen" : ""}">
        <span class="san">${p.san}</span>
        <span class="bar"><span style="width:${(100 * p.prob).toFixed(1)}%"></span></span>
        <span class="prob">${pct(p.prob)}</span></li>`,
    )
    .join("");
}

function renderMoves() {
  const sans = state.game.history();
  let html = "";
  for (let i = 0; i < sans.length; i += 2) {
    html += `<li><span class="n">${i / 2 + 1}.</span><span>${sans[i]}</span><span>${sans[i + 1] ?? ""}</span></li>`;
  }
  $("moves").innerHTML = html;
  $("moves").scrollTop = $("moves").scrollHeight;
}

function pct(p) {
  return p >= 0.995 ? ">99%" : p < 0.005 ? "<1%" : `${Math.round(100 * p)}%`;
}

init();
