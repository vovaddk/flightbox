// Take the screenshots for the README, and check the pages while doing it.
//
//   uv run flightbox demo demo && node scripts/screenshots.mjs demo docs
//
// Drives an installed Chrome over the DevTools protocol, so there is nothing to install.
// Fails if a page logs an error or is wider than the screen.
import { spawn } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [source, target] = process.argv.slice(2).map((path) => resolve(path));
const chrome = process.env.CHROME ?? "C:/Program Files/Google/Chrome/Application/chrome.exe";
const DESKTOP = { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false };
const PHONE = { width: 390, height: 844, deviceScaleFactor: 2, mobile: true };

const SHOTS = [
  { file: "report-desktop.png", page: "demo-many-faults.html", screen: DESKTOP },
  { file: "charts-desktop.png", page: "demo-many-faults.html", screen: { ...DESKTOP, height: 1250 }, scroll: ".charts", hover: [660, 620] },
  { file: "charts-dark.png", page: "demo-weak-motor.html", screen: { ...DESKTOP, height: 1100 }, dark: true, scroll: "figure:nth-of-type(6)", hover: [700, 400] },
  { file: "report-phone.png", page: "demo-many-faults.html", screen: PHONE },
  { file: "charts-phone.png", page: "demo-many-faults.html", screen: PHONE, scroll: ".charts", hover: [230, 700] },
  { file: "fleet-desktop.png", page: "fleet.html", screen: { ...DESKTOP, height: 1180 } },
  { file: "fleet-phone.png", page: "fleet.html", screen: PHONE },
];

const profile = await mkdtemp(join(tmpdir(), "flightbox-chrome-"));
const browser = spawn(chrome, [
  "--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`,
  "--no-first-run", "--hide-scrollbars", "about:blank",
]);
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

try {
  let port;
  for (let i = 0; i < 100 && !port; i++) {
    await sleep(100);
    port = await readFile(join(profile, "DevToolsActivePort"), "utf8").then((t) => t.split("\n")[0], () => null);
  }
  const targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
  const socket = new WebSocket(targets.find((t) => t.type === "page").webSocketDebuggerUrl);
  await new Promise((done) => (socket.onopen = done));
  const waiting = new Map();
  const problems = [];
  let loaded = () => {};
  let id = 0;
  socket.onmessage = ({ data }) => {
    const message = JSON.parse(data);
    if (message.id) waiting.get(message.id)(message);
    if (message.method === "Page.loadEventFired") loaded();
    if (message.method === "Runtime.exceptionThrown") problems.push(message.params.exceptionDetails.exception?.description);
    if (message.method === "Log.entryAdded") problems.push(message.params.entry.text);
  };
  const send = (method, params = {}) =>
    new Promise((done, fail) => {
      waiting.set(++id, (m) => (m.error ? fail(new Error(`${method}: ${m.error.message}`)) : done(m.result)));
      socket.send(JSON.stringify({ id, method, params }));
    });
  const run = async (expression) => (await send("Runtime.evaluate", { expression, returnByValue: true })).result.value;

  for (const domain of ["Page", "Runtime", "Log"]) await send(`${domain}.enable`);
  for (const shot of SHOTS) {
    await send("Emulation.setDeviceMetricsOverride", shot.screen);
    await send("Emulation.setTouchEmulationEnabled", { enabled: shot.screen.mobile });
    await send("Emulation.setEmulatedMedia", {
      features: [{ name: "prefers-color-scheme", value: shot.dark ? "dark" : "light" }],
    });
    const load = new Promise((done) => (loaded = done));
    await send("Page.navigate", { url: pathToFileURL(join(source, shot.page)).href });
    await load;
    if (shot.scroll) await run(`document.querySelector(${JSON.stringify(shot.scroll)}).scrollIntoView()`);
    await sleep(300);
    if (shot.hover) {
      const [x, y] = shot.hover;
      if (shot.screen.mobile) {
        await send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [{ x, y }] });
        await send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
      } else {
        await send("Input.dispatchMouseEvent", { type: "mouseMoved", x, y });
      }
      await sleep(100);
    }
    const [content, screen] = await run("[document.documentElement.scrollWidth, innerWidth]");
    if (content > screen) problems.push(`${shot.file}: page is ${content} px wide on a ${screen} px screen`);
    const { data } = await send("Page.captureScreenshot", { format: "png" });
    await writeFile(join(target, shot.file), Buffer.from(data, "base64"));
    console.log(`${shot.file}: ok`);
  }
  await send("Browser.close").catch(() => {});
  if (problems.length) {
    console.error(problems.join("\n"));
    process.exitCode = 1;
  }
} finally {
  browser.kill();
  await sleep(500);
  await rm(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
}
