// Screenshot of the running demo -> slides/assets/demo_screenshot.png
// Start the app first (python app/app.py), then: cd slides && node screenshot_demo.js
const fs = require("fs");
const puppeteer = require("puppeteer-core");
const ex = require("../app/examples/examples.json")[0];

(async () => {
  fs.mkdirSync(__dirname + "/assets", { recursive: true });
  const browser = await puppeteer.launch({
    executablePath: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    headless: true,
    defaultViewport: { width: 1360, height: 860, deviceScaleFactor: 2 },
  });
  const page = await browser.newPage();
  await page.goto(process.env.DEMO_URL || "http://127.0.0.1:7860", { waitUntil: "networkidle2" });
  const [subj, body] = await page.$$("textarea");
  await subj.type(ex.subject);
  await body.type(ex.body.slice(0, 500));
  for (const b of await page.$$("button")) {
    if ((await b.evaluate((e) => e.innerText.trim())) === "Analiz et") { await b.click(); break; }
  }
  await new Promise((r) => setTimeout(r, 6000));
  await page.screenshot({ path: __dirname + "/assets/demo_screenshot.png" });
  await browser.close();
  console.log("saved slides/assets/demo_screenshot.png");
})();
