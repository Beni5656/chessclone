// Loads the personal model (ONNX, int8 weights) and predicts move probabilities.
// Uses the global `ort` from onnxruntime-web (loaded by a <script> tag in index.html).

import { encodePosition, eloBucket } from "./encode.js";

export class Clone {
  static async load(baseUrl, onProgress = () => {}) {
    const meta = await (await fetch(`${baseUrl}/meta.json`)).json();
    const bytes = await fetchWithProgress(`${baseUrl}/model.onnx`, onProgress);
    ort.env.wasm.numThreads = 1; // static hosting has no cross-origin isolation, so no threads
    const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
    return new Clone(session, meta);
  }

  constructor(session, meta) {
    this.session = session;
    this.meta = meta;
    this.moveIndex = new Map(meta.moves.map((m, i) => [m, i]));
  }

  // Ratings are Chess.com ratings; the model's Lichess-scale offset is applied here.
  // Returns legal moves sorted by probability: [{ uci, san, prob }].
  async predict(game, selfRating, opponentRating) {
    const { board, legal } = encodePosition(game, this.moveIndex);
    if (legal.length === 0) throw new Error("No legal moves in this position");
    const bucket = (r) => BigInt(eloBucket(r + this.meta.elo_offset, this.meta.elo_buckets));
    const feeds = {
      boards: new ort.Tensor("float32", board, [1, 18, 8, 8]),
      elo_self: new ort.Tensor("int64", BigInt64Array.from([bucket(selfRating)]), [1]),
      elo_oppo: new ort.Tensor("int64", BigInt64Array.from([bucket(opponentRating)]), [1]),
    };
    const logits = (await this.session.run(feeds)).logits.data;

    // Softmax over legal moves only (the same masking used in training and evaluation).
    const scores = legal.map((l) => logits[l.index]);
    const max = Math.max(...scores);
    const exps = scores.map((s) => Math.exp(s - max));
    const total = exps.reduce((a, b) => a + b, 0);
    const san = new Map(game.moves({ verbose: true }).map((m) => [m.from + m.to + (m.promotion ?? ""), m.san]));
    return legal
      .map((l, i) => ({ uci: l.uci, san: san.get(l.uci), prob: exps[i] / total }))
      .sort((a, b) => b.prob - a.prob);
  }
}

async function fetchWithProgress(url, onProgress) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Could not download ${url}: HTTP ${resp.status}`);
  const total = Number(resp.headers.get("Content-Length")) || 0;
  const reader = resp.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    onProgress(received, total);
  }
  const out = new Uint8Array(received);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.length;
  }
  return out;
}

// Pick a move: the single most likely one, or a weighted random draw ("nucleus"
// sampling). The draw only considers the most likely moves that together cover TOP_P of
// the probability, so the clone varies its play like a human without making moves
// it almost never would (sampling the full spread occasionally produced 1.a4).
const TOP_P = 0.9;

export function chooseMove(predictions, mode) {
  if (mode === "top") return predictions[0];
  const nucleus = [];
  let mass = 0;
  for (const p of predictions) {
    nucleus.push(p);
    mass += p.prob;
    if (mass >= TOP_P) break;
  }
  let r = Math.random() * mass;
  for (const p of nucleus) {
    r -= p.prob;
    if (r <= 0) return p;
  }
  return nucleus[nucleus.length - 1];
}
