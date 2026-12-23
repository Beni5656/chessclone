// A small click-to-move chessboard, rendered from a chess.js game.
// No dependencies; pieces are Unicode glyphs with text presentation (U+FE0E).

const GLYPH = { k: "\u265A", q: "\u265B", r: "\u265C", b: "\u265D", n: "\u265E", p: "\u265F" };
const FILES = "abcdefgh";

export class Board {
  constructor(el, { onMove }) {
    this.el = el;
    this.onMove = onMove; // ({ from, to, promotion }) => void
    this.orientation = "w";
    this.interactive = false;
    this.selected = null;
    this.lastMove = null;
    this.el.addEventListener("click", (e) => this.#click(e));
  }

  render(game) {
    this.game = game;
    const rows = game.board();
    const targets = this.selected ? game.moves({ square: this.selected, verbose: true }).map((m) => m.to) : [];
    const checkSq = game.inCheck() ? findKing(rows, game.turn()) : null;
    const ranks = this.orientation === "w" ? [7, 6, 5, 4, 3, 2, 1, 0] : [0, 1, 2, 3, 4, 5, 6, 7];
    const files = this.orientation === "w" ? [0, 1, 2, 3, 4, 5, 6, 7] : [7, 6, 5, 4, 3, 2, 1, 0];

    let html = "";
    for (const r of ranks) {
      for (const f of files) {
        const sq = FILES[f] + (r + 1);
        const piece = rows[7 - r][f];
        const cls = ["sq", (r + f) % 2 ? "light" : "dark"];
        if (this.lastMove && (sq === this.lastMove.from || sq === this.lastMove.to)) cls.push("last");
        if (sq === this.selected) cls.push("selected");
        if (sq === checkSq) cls.push("check");
        if (targets.includes(sq)) cls.push(piece ? "capture" : "target");
        const label = [
          f === files[0] ? `<span class="coord rank">${r + 1}</span>` : "",
          r === ranks[7] ? `<span class="coord file">${FILES[f]}</span>` : "",
        ].join("");
        const glyph = piece ? `<span class="piece ${piece.color === "w" ? "white" : "black"}">${GLYPH[piece.type]}\uFE0E</span>` : "";
        html += `<div class="${cls.join(" ")}" data-sq="${sq}" role="gridcell" aria-label="${sq}${piece ? " " + piece.color + piece.type : ""}">${label}${glyph}</div>`;
      }
    }
    this.el.innerHTML = html;
  }

  #click(e) {
    const cell = e.target.closest(".sq");
    if (!cell || !this.interactive) return;
    const sq = cell.dataset.sq;
    const piece = this.game.get(sq);

    if (this.selected) {
      const moves = this.game.moves({ square: this.selected, verbose: true }).filter((m) => m.to === sq);
      if (moves.length) {
        const from = this.selected;
        this.selected = null;
        if (moves.some((m) => m.promotion)) this.#askPromotion(from, sq);
        else this.onMove({ from, to: sq });
        return;
      }
    }
    this.selected = piece && piece.color === this.game.turn() && sq !== this.selected ? sq : null;
    this.render(this.game);
  }

  #askPromotion(from, to) {
    const color = this.game.turn() === "w" ? "white" : "black";
    const picker = document.createElement("div");
    picker.className = "promotion";
    picker.innerHTML =
      `<p>Promote to</p><div>` +
      ["q", "r", "b", "n"].map((p) => `<button data-p="${p}" class="piece ${color}" aria-label="promote to ${p}">${GLYPH[p]}\uFE0E</button>`).join("") +
      `</div>`;
    picker.addEventListener("click", (e) => {
      const btn = e.target.closest("button");
      if (!btn) return;
      picker.remove();
      this.onMove({ from, to, promotion: btn.dataset.p });
    });
    this.el.parentElement.appendChild(picker);
  }
}

function findKing(rows, color) {
  for (let i = 0; i < 8; i++)
    for (let f = 0; f < 8; f++) {
      const p = rows[i][f];
      if (p && p.type === "k" && p.color === color) return FILES[f] + (8 - i);
    }
  return null;
}
