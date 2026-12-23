// Checks web/js/encode.js against Python on every position in tests/js/fixture.json.
// Setup: cd tests/js && npm install && python make_fixture.py ../../data/<user>.pgn && node encode.test.mjs
import { readFileSync } from "node:fs";
import { Chess } from "chess.js";
import { encodePosition, eloBucket } from "../../web/js/encode.js";
const fx = JSON.parse(readFileSync(new URL("./fixture.json", import.meta.url)));
const moveIndex = new Map(fx.moves_vocab.map((m, i) => [m, i]));
let n = 0, bad = 0;
for (const g of fx.games) {
  const game = new Chess();
  g.moves.forEach((uci, i) => {
    const { board, legal } = encodePosition(game, moveIndex);
    const nz = []; board.forEach((v, j) => { if (v) nz.push(j); });
    const li = legal.map(l => l.index).sort((a, b) => a - b);
    const exp = g.positions[i];
    const ok = JSON.stringify(nz) === JSON.stringify(exp.nz) && JSON.stringify(li) === JSON.stringify(exp.legal);
    if (!ok && bad++ < 5) console.log("MISMATCH", game.fen(), { nzJs: nz.length, nzPy: exp.nz.length, legalJs: li.length, legalPy: exp.legal.length });
    n++;
    game.move({ from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci[4] });
  });
}
const buckets = [[1099,0],[1100,1],[1199,1],[1250,2],[1999,9],[2000,10],[2600,10]].every(([e,b]) => eloBucket(e) === b);
console.log(`positions ${n}, mismatches ${bad}, elo buckets ok: ${buckets}`);
if (bad || !buckets) process.exit(1);
