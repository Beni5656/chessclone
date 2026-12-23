// Learning curve: test move-match accuracy of the personal model by number of training
// games (results/beni0995_learning_curve.md). Drawn as a small inline SVG.

const POINTS = [
  { games: 0, label: "0 (generic)", acc: 51.0 },
  { games: 50, label: "50", acc: 51.2 },
  { games: 200, label: "200", acc: 53.7 },
  { games: 500, label: "500", acc: 53.1 },
  { games: 1000, label: "1,000", acc: 53.7 },
  { games: 1219, label: "1,219", acc: 53.9 },
];
const GENERIC = 51.0;

export function drawLearningCurve(el) {
  const W = 640, H = 236, x0 = 56, x1 = 600, lo = 50, hi = 55;
  const X = (i) => x0 + (i * (x1 - x0)) / (POINTS.length - 1);
  const Y = (v) => 166 - ((v - lo) / (hi - lo)) * 150;
  const path = POINTS.map((p, i) => `${i ? "L" : "M"}${X(i)} ${Y(p.acc)}`).join(" ");
  const labelY = (p, i) => (i === 1 ? Y(p.acc) + 22 : Y(p.acc) - 12);

  el.innerHTML = `
  <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Learning curve: about 200 games captures almost all of the gain">
    <line x1="${x0}" x2="${x1}" y1="${Y(GENERIC)}" y2="${Y(GENERIC)}" class="ref"/>
    <text x="${x1}" y="${Y(GENERIC) + 18}" text-anchor="end" class="muted">Generic Maia-2: ${GENERIC.toFixed(1)}%</text>
    <path d="${path}" class="line"/>
    ${POINTS.map(
      (p, i) => `<circle cx="${X(i)}" cy="${Y(p.acc)}" r="4.5" class="dot"><title>${p.label} training games: ${p.acc.toFixed(1)}%</title></circle>
      <text x="${X(i)}" y="${labelY(p, i)}" text-anchor="middle" class="${p.games === 200 ? "strong" : ""}">${p.acc.toFixed(1)}%</text>
      <text x="${X(i)}" y="202" text-anchor="middle" class="muted">${p.label}</text>`,
    ).join("")}
    <line x1="${x0 - 20}" x2="${x1 + 20}" y1="184" y2="184" class="axis"/>
    <text x="${(x0 + x1) / 2}" y="228" text-anchor="middle" class="muted small">Training games, most recent N (evenly spaced, not to scale)</text>
  </svg>`;
}
