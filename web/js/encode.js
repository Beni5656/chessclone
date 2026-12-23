// Turn a chess.js position into the exact inputs Maia-2 was trained on.
// Mirrors maia2.utils.board_to_tensor + maia2.inference.preprocessing (Python):
//  - The model always sees the side to move as White. If Black is to move, the board
//    is mirrored (ranks flipped, colours swapped) and so are the moves.
//  - 18 planes of 8x8: 6 white piece types, 6 black, side-to-move, 4 castling rights,
//    en passant square. Plane index p, rank r, file f -> p*64 + r*8 + f.
//  - Ratings are bucketed: <1100, 1100-1199, ..., 1900-1999, >=2000 (11 buckets).
// This file has no dependencies so it can be tested in Node against Python output.

const PIECE_PLANE = { p: 0, n: 1, b: 2, r: 3, q: 4, k: 5 };
const FILES = "abcdefgh";

export function mirrorSquare(sq) {
  return sq[0] + String(9 - Number(sq[1]));
}

export function mirrorMove(uci) {
  return mirrorSquare(uci.slice(0, 2)) + mirrorSquare(uci.slice(2, 4)) + uci.slice(4);
}

export function eloBucket(elo, { start = 1100, end = 2000, step = 100 } = {}) {
  if (elo < start) return 0;
  if (elo >= end) return (end - start) / step + 1;
  return Math.floor((elo - start) / step) + 1;
}

function moveUci(m) {
  return m.from + m.to + (m.promotion ?? "");
}

// game: a chess.js Chess instance. moveIndex: Map from UCI string to vocabulary index.
// Returns { board: Float32Array(1152), legal: [{ uci, index }] } where uci is the real
// (un-mirrored) move and index is its slot in the model's output.
export function encodePosition(game, moveIndex) {
  const flip = game.turn() === "b";
  const planes = new Float32Array(18 * 64);
  const rows = game.board(); // rows[0] is rank 8

  for (let i = 0; i < 8; i++) {
    for (let f = 0; f < 8; f++) {
      const piece = rows[i][f];
      if (!piece) continue;
      let rank = 7 - i; // 0-based rank
      let white = piece.color === "w";
      if (flip) {
        rank = 7 - rank;
        white = !white;
      }
      const plane = PIECE_PLANE[piece.type] + (white ? 0 : 6);
      planes[plane * 64 + rank * 8 + f] = 1;
    }
  }

  // After mirroring, the side to move is always White.
  planes.fill(1, 12 * 64, 13 * 64);

  const castling = game.fen().split(" ")[2];
  const has = (c) => castling.includes(c);
  // Mirrored: our side's rights come from Black's letters.
  const rights = flip ? [has("k"), has("q"), has("K"), has("Q")] : [has("K"), has("Q"), has("k"), has("q")];
  rights.forEach((on, j) => {
    if (on) planes.fill(1, (13 + j) * 64, (14 + j) * 64);
  });

  const moves = game.moves({ verbose: true });
  // python-chess's FEN only records an en passant square when a capture there is legal.
  const ep = moves.find((m) => m.flags.includes("e"));
  if (ep) {
    const sq = flip ? mirrorSquare(ep.to) : ep.to;
    planes[17 * 64 + (Number(sq[1]) - 1) * 8 + FILES.indexOf(sq[0])] = 1;
  }

  const legal = moves.map((m) => {
    const uci = moveUci(m);
    const key = flip ? mirrorMove(uci) : uci;
    const index = moveIndex.get(key);
    if (index === undefined) throw new Error(`Move ${uci} (model frame ${key}) is not in the vocabulary`);
    return { uci, index };
  });

  return { board: planes, legal };
}
