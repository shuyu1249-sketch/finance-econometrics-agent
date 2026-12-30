/**
 * A13 截图工具：用 Chromium 内核浏览器（Edge/Chrome）的 CDP 协议，
 * 在**真实运行的前端页面**上设置用户凭证、打开结果页并截图。
 *
 * 只做三件事：navigate、localStorage.setItem（用户会话凭证）、captureScreenshot。
 * 页面上展示的数据全部由页面自己从后端接口读取，脚本不注入任何结果数据。
 *
 * 用法：
 *   node tools/a13_shot.js --base http://127.0.0.1:8011 --token <guest-token> \
 *        --hash "#/result/EXP20261221-0001" --out shot.png [--width 1440] [--height 1000] [--wait 3000] [--full]
 *
 * 环境变量 CDP_PORT（默认 9333）指向已启动的浏览器调试端口。
 */
const fs = require("fs");

function arg(name, def) {
  const i = process.argv.indexOf("--" + name);
  if (i < 0) return def;
  const v = process.argv[i + 1];
  if (v === undefined || v.startsWith("--")) return true;
  return v;
}

const BASE = String(arg("base", "http://127.0.0.1:8011")).replace(/\/+$/, "");
const TOKEN = String(arg("token", ""));
const HASH = String(arg("hash", "#/workbench"));
const OUT = String(arg("out", "shot.png"));
const WIDTH = parseInt(arg("width", "1440"), 10);
const HEIGHT = parseInt(arg("height", "1000"), 10);
const WAIT = parseInt(arg("wait", "3000"), 10);
const CLICK = arg("click", "") === true ? "" : String(arg("click", ""));
const SEL = arg("sel", "") === true ? "" : String(arg("sel", ""));
const SLICES = parseInt(arg("slices", "1"), 10);
const FULL = arg("full", false) !== false;
const CDP_PORT = parseInt(arg("cdp", process.env.CDP_PORT || "9333"), 10);

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function newTarget() {
  let res = await fetch(`http://127.0.0.1:${CDP_PORT}/json/new?about:blank`, { method: "PUT" });
  if (!res.ok) res = await fetch(`http://127.0.0.1:${CDP_PORT}/json/new?about:blank`);
  if (!res.ok) throw new Error("无法创建标签页：" + res.status);
  return res.json();
}

class CDP {
  constructor(ws) {
    this.ws = ws;
    this.id = 0;
    this.pending = new Map();
    this.events = [];
    ws.addEventListener("message", (ev) => {
      let msg;
      try { msg = JSON.parse(ev.data); } catch (e) { return; }
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(msg.error.message || JSON.stringify(msg.error)));
        else resolve(msg.result);
      } else if (msg.method) {
        this.events.push(msg);
      }
    });
  }
  send(method, params) {
    const id = ++this.id;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params: params || {} }));
      setTimeout(() => {
        if (this.pending.has(id)) {
          this.pending.delete(id);
          reject(new Error("CDP 超时：" + method));
        }
      }, 30000);
    });
  }
}

async function waitLoad(cdp, ms) {
  const deadline = Date.now() + ms;
  let loaded = false;
  while (Date.now() < deadline) {
    if (cdp.events.some((e) => e.method === "Page.loadEventFired")) { loaded = true; break; }
    await sleep(150);
  }
  return loaded;
}

(async () => {
  const target = await newTarget();
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener("open", resolve);
    ws.addEventListener("error", (e) => reject(new Error("WS 连接失败")));
  });
  const cdp = new CDP(ws);
  await cdp.send("Page.enable");
  await cdp.send("Runtime.enable");
  await cdp.send("Emulation.setDeviceMetricsOverride", {
    width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false,
  });

  /* 1) 在页面任何脚本执行前写入普通用户会话凭证：
        用 addScriptToEvaluateOnNewDocument 保证不会被页面自己新建的会话覆盖 */
  if (TOKEN) {
    await cdp.send("Page.addScriptToEvaluateOnNewDocument", {
      source: `try{localStorage.setItem("fma.user_token", ${JSON.stringify(TOKEN)});}catch(e){}`,
    });
  }
  cdp.events.length = 0;

  /* 2) 打开目标路由，等页面自己把数据读回来 */
  await cdp.send("Page.navigate", { url: BASE + "/" + HASH });
  await waitLoad(cdp, 20000);
  await sleep(WAIT);

  /* 可选：先点一下页面上的真实控件（例如切到第二个模型的标签页），再截图 */
  if (CLICK) {
    const hit = await cdp.send("Runtime.evaluate", {
      expression: `(function(){var el=document.querySelector(${JSON.stringify(CLICK)});if(!el)return "miss";el.click();return "ok";})()`,
      returnByValue: true,
    });
    console.log("click=" + JSON.stringify(hit.result && hit.result.value));
    await sleep(1200);
  }

  const dims = await cdp.send("Runtime.evaluate", {
    expression: "JSON.stringify({h: Math.max(document.documentElement.scrollHeight, document.body.scrollHeight), w: document.documentElement.clientWidth, tok: (localStorage.getItem('fma.user_token')||'').slice(0,12), hero: !!document.querySelector('.rhero'), heroText: (document.querySelector('.rhero h1')||{}).textContent||'', live: ((document.querySelector('.rlive')||document.querySelector('.rnote')||{}).textContent||'').slice(0,120), tabs: document.querySelectorAll('.rtab').length, secs: document.querySelectorAll('.rsec').length, err: (document.querySelector('.emptyst .t')||{}).textContent||''})",
    returnByValue: true,
  });
  let info = { h: HEIGHT, w: WIDTH, err: "" };
  try { info = JSON.parse(dims.result.value); } catch (e) { }
  /* 只截某个区块（例如 A14 运行记录面板）：先量出元素位置，再用 clip 截图。
     长条页面整页截图会超过图片尺寸上限，区块截图更清楚。 */
  if (SEL) {
    const box = await cdp.send("Runtime.evaluate", {
      expression: `(function(){var el=document.querySelector(${JSON.stringify(SEL)});if(!el)return "miss";
        var r=el.getBoundingClientRect();
        return JSON.stringify({x:r.left+window.scrollX,y:r.top+window.scrollY,w:r.width,h:r.height});})()`,
      returnByValue: true,
    });
    let r = null;
    try { r = JSON.parse(box.result.value); } catch (e) { r = null; }
    if (!r || typeof r !== "object") {
      console.error("找不到区块：" + SEL);
      process.exit(2);
    }
    if (r.h > HEIGHT) {
      await cdp.send("Emulation.setDeviceMetricsOverride", {
        width: WIDTH, height: Math.min(Math.ceil(r.h) + 40, 20000), deviceScaleFactor: 1, mobile: false,
      });
      await sleep(400);
    }
    const slices = Math.max(1, SLICES);
    const partH = r.h / slices;
    const outs = [];
    for (let i = 0; i < slices; i++) {
      const y = r.y + i * partH;
      const h = i === slices - 1 ? r.h - i * partH : partH;
      const clipShot = await cdp.send("Page.captureScreenshot", {
        format: "png", fromSurface: true, captureBeyondViewport: true,
        clip: { x: r.x, y: y, width: r.w, height: h, scale: 1 },
      });
      const file = slices === 1 ? OUT : OUT.replace(/\.png$/i, "-" + (i + 1) + ".png");
      fs.writeFileSync(file, Buffer.from(clipShot.data, "base64"));
      outs.push(file);
    }
    console.log(JSON.stringify({ out: OUT, outs: outs, slices: slices, height: Math.round(r.h),
      width: Math.round(r.w), token: info.tok || "", hero: !!info.hero, heroText: info.heroText || "",
      live: info.live || "", tabs: info.tabs || 0, sections: info.secs || 0, notice: "", selector: SEL }));
    try { ws.close(); } catch (e) { }
    process.exit(0);
  }
  /* 整页截图：把视口高度调到内容高度再截（只给 clip 在 headless 下会被裁成视口高） */
  if (FULL && info.h && info.h > HEIGHT) {
    await cdp.send("Emulation.setDeviceMetricsOverride", {
      width: WIDTH, height: Math.min(info.h, 20000), deviceScaleFactor: 1, mobile: false,
    });
    await sleep(400);
  }
  const shot = await cdp.send("Page.captureScreenshot", {
    format: "png", fromSurface: true, captureBeyondViewport: true,
  });
  fs.writeFileSync(OUT, Buffer.from(shot.data, "base64"));
  console.log(JSON.stringify({ out: OUT, height: info.h, width: info.w, token: info.tok || "",
    hero: !!info.hero, heroText: info.heroText || "", live: info.live || "",
    tabs: info.tabs || 0, sections: info.secs || 0, notice: info.err || "" }));
  try { ws.close(); } catch (e) { }
  process.exit(0);
})().catch((e) => {
  console.error("截图失败：" + (e && e.message));
  process.exit(1);
});
