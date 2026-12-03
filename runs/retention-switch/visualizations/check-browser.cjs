const assert = require("node:assert/strict");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("/home/daniel/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright");

(async () => {
  const browser = await chromium.launch({executablePath: "/usr/bin/google-chrome", headless: true,
    args: ["--disable-background-networking", "--disable-component-update", "--disable-sync",
           "--disable-dev-shm-usage", "--disable-breakpad", "--host-resolver-rules=MAP * ~NOTFOUND"]});
  try {
    const context = await browser.newContext({viewport: {width: 830, height: 1150}, colorScheme: "light"});
    await context.route(/^https?:/, route => route.abort());
    const page = await context.newPage();
    const errors = [];
    page.on("pageerror", e => errors.push(String(e)));
    await page.goto(pathToFileURL(path.resolve(__dirname, "../../../docs/retention-schedule.html")).href);
    const frame = page.frameLocator("iframe");
    const part = name => frame.locator("[data-" + name + "]");
    const lanes = frame.locator(".dt-rail");
    const summary = part("inspection");
    await lanes.first().waitFor();
    assert.equal(await lanes.count(), 4);
    assert.equal(await summary.textContent(), "Dreaming · update 2 · 16 dreams");
    await part("day").selectOption("3");
    await part("method").selectOption("replay");
    async function setStep(n) {
      await part("step").fill(String(n));
      await part("step").press("Tab");
    }
    await setStep(2);
    assert.match(await summary.textContent(), /3 stored Dutch \+ 13 stored German/);
    await part("details").locator("summary").click();
    assert.equal(await part("ids").locator("li").count(), 16);
    assert.equal(await part("ids").locator("li").first().textContent(), "DE-123");
    await part("details").locator("summary").click();
    assert.match(await part("lanes").innerText(), /2,363 stored Dutch \+ 2,437 stored German/);
    await part("method").selectOption("replay_interleaved");
    await setStep(3);
    assert.match(await summary.textContent(), /stored/);
    await part("method").selectOption("replay");
    assert.match(await summary.textContent(), /16 fresh German/);
    await part("seed").selectOption("1");
    await setStep(2);
    assert.match(await summary.textContent(), /6 stored Dutch \+ 10 stored German/);
    await setStep(415);
    assert.match(await summary.textContent(), /update 415/);
    await part("method").selectOption("plain");
    assert.equal(await part("step").inputValue(), "114");
    await part("day").selectOption("1");
    assert.equal(await lanes.count(), 1);
    assert.match(await part("lanes").innerText(), /1,824 fresh Dutch/);
    assert.equal(await part("step").getAttribute("max"), "114");
    await part("day").selectOption("3");
    await part("seed").selectOption("0");
    const replay = lanes.nth(2);
    const box = await replay.boundingBox();
    await replay.click({position: {x: (228.4 / 414) * box.width, y: box.height / 2}});
    assert.equal(await part("step").inputValue(), "229");
    await setStep(2);
    const root = frame.locator("#dt-training-schedule");
    const overflow = () => root.evaluate(n => {
      const d = n.ownerDocument;
      return {width: d.documentElement.clientWidth, scroll: d.documentElement.scrollWidth,
              lanes: n.querySelectorAll(".dt-rail").length,
              fills: [...new Set([...n.querySelectorAll(".dt-rail rect[data-tooltip]")].map(r => getComputedStyle(r).fill))]};
    });
    let metrics = await overflow();
    assert.ok(metrics.scroll <= metrics.width + 1, JSON.stringify(metrics));
    assert.equal(metrics.fills.length, 4, JSON.stringify(metrics));
    await root.screenshot({path: path.join(__dirname, "schedule-desktop.png")});
    await page.setViewportSize({width: 320, height: 1400});
    await page.emulateMedia({colorScheme: "dark"});
    await page.waitForTimeout(150);
    metrics = await overflow();
    assert.ok(metrics.scroll <= metrics.width + 1, JSON.stringify(metrics));
    assert.equal(metrics.fills.length, 4, JSON.stringify(metrics));
    await root.screenshot({path: path.join(__dirname, "schedule-mobile.png")});
    assert.deepEqual(errors, []);
    console.log("Desktop, mobile, four source colors, exact mixed batches, both seeds, all days, and batch navigation verified.");
  } finally {
    await browser.close();
  }
})().catch(error => {console.error(error); process.exitCode=1;});
