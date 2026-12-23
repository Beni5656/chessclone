// End-to-end check of the web demo in headless Chrome: loads the model, plays moves by
// clicking, checks the clone replies, take back, playing Black; saves screenshots.
// Setup: serve web/ (cd web && python -m http.server 8765), then: node e2e.test.mjs [screenshot dir]
// Env: CHROME_PATH (default: Windows Chrome), DEMO_URL (default http://127.0.0.1:8765/)
import puppeteer from "puppeteer-core";
const out = process.argv[2] ?? ".";
const browser = await puppeteer.launch({ executablePath: process.env.CHROME_PATH ?? "C:/Program Files/Google/Chrome/Application/chrome.exe", headless: true, args: ["--no-sandbox"] });
const page = await browser.newPage();
await page.setViewport({ width: 1280, height: 900 });
const errors = [];
page.on("console", m => { if (m.type() === "error" || m.type() === "warning") errors.push(`${m.type()}: ${m.text()}`); });
page.on("pageerror", e => errors.push("pageerror: " + e.message));
const t0 = Date.now();
await page.goto(process.env.DEMO_URL ?? "http://127.0.0.1:8765/", { waitUntil: "domcontentloaded" });
await page.waitForFunction(() => document.getElementById("loading").hidden || document.getElementById("loading").classList.contains("error"), { timeout: 180000 });
console.log("model loaded in", ((Date.now() - t0) / 1000).toFixed(1), "s; status:", await page.$eval("#status", e => e.textContent), "| load text:", await page.$eval("#load-text", e => e.textContent));
await page.waitForFunction(() => document.querySelectorAll("#thoughts li").length > 0, { timeout: 30000 });
console.log("predictions for your side:", await page.$$eval("#thoughts li", ls => ls.map(l => l.innerText.replace(/\s+/g, " ")).join(" | ")));
const play = async (from, to) => {
  await page.click(`[data-sq="${from}"]`); await page.click(`[data-sq="${to}"]`);
  await page.waitForFunction(() => document.getElementById("status").textContent === "Your move" && document.querySelectorAll("#thoughts li").length && document.getElementById("thoughts-title").textContent.startsWith("If Beni"), { timeout: 30000 });
  console.log(`after ${from}${to}:`, await page.$eval("#verdict", e => e.textContent), "|", await page.$$eval("#moves li", ls => ls.map(l => l.innerText.replace(/\s+/g, " ")).join(" ")));
};
await play("e2", "e4");
await page.screenshot({ path: out + "/shot1.png" });
await play("g1", "f3");
await play("f1", "c4");
const t1 = Date.now();
await page.click("#undo");
await page.waitForFunction(() => document.getElementById("status").textContent === "Your move", { timeout: 30000 });
console.log("after take back:", await page.$$eval("#moves li", ls => ls.map(l => l.innerText.replace(/\s+/g, " ")).join(" ")));
await page.select("#side", "b"); await page.click("#new-game");
await page.waitForFunction(() => document.querySelectorAll("#moves li").length === 1 && document.getElementById("status").textContent === "Your move", { timeout: 30000 });
console.log("as black, clone opened with:", await page.$eval("#moves li", e => e.innerText.replace(/\s+/g, " ")), "| thoughts title:", await page.$eval("#thoughts-title", e => e.textContent));
await page.screenshot({ path: out + "/shot2.png", fullPage: true });
await page.setViewport({ width: 390, height: 844, isMobile: true });
await page.waitForFunction(() => document.getElementById("loading").hidden, { timeout: 120000 }); await new Promise(r => setTimeout(r, 1500)); await page.screenshot({ path: out + "/shot_mobile.png" });
console.log("errors/warnings:", errors.length ? errors : "none");
if (errors.length) process.exitCode = 1;
await browser.close();
