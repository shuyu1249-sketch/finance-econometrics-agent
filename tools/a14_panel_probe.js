/**
 * A14 页面探针：打开真实运行的前端页面，把「运行记录与追溯（A14）」区块的实际内容读出来。
 * 只做 navigate + evaluate，不注入任何数据；用于确认 record 区块是否真的渲染了内容。
 *
 * 用法：
 *   node tools/a14_panel_probe.js --base http://127.0.0.1:8011 --token <guest-token> \
 *        --hash "#/result/EXP..." [--cdp 9333] [--wait 5000]
 */
const arg = (name, def) => {
  const i = process.argv.indexOf("--" + name);
  if (i < 0) return def;
  const v = process.argv[i + 1];
  if (v === undefined || v.startsWith("--")) return true;
  return v;
};

const BASE = String(arg("base", "http://127.0.0.1:8011")).replace(/\/+$/, "");
const TOKEN = String(arg("token", ""));
const HASH = String(arg("hash", "#/workbench"));
const WAIT = parseInt(arg("wait", "5000"), 10);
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
    ws.addEventListener("message", (ev) => {
      let msg;
      try { msg = JSON.parse(ev.data); } catch (e) { return; }
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(msg.error.message || JSON.stringify(msg.error)));
        else resolve(msg.result);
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

(async () => {
  const target = await newTarget();
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener("open", resolve);
    ws.addEventListener("error", () => reject(new Error("WS 连接失败")));
  });
  const cdp = new CDP(ws);
  await cdp.send("Page.enable");
  await cdp.send("Runtime.enable");
  const logs = [];
  ws.addEventListener("message", (ev) => {
    try {
      const m = JSON.parse(ev.data);
      if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") {
        logs.push((m.params.args || []).map((a) => a.value || a.description || "").join(" ").slice(0, 200));
      }
      if (m.method === "Runtime.exceptionThrown") {
        logs.push("EXC " + ((m.params.exceptionDetails.exception || {}).description || "").slice(0, 300));
      }
    } catch (e) { /* ignore */ }
  });
  await cdp.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 1000, deviceScaleFactor: 1, mobile: false });
  if (TOKEN) {
    await cdp.send("Page.addScriptToEvaluateOnNewDocument", {
      source: `try{localStorage.setItem("fma.user_token", ${JSON.stringify(TOKEN)});}catch(e){}`,
    });
  }
  await cdp.send("Page.navigate", { url: BASE + "/" + HASH });
  await sleep(WAIT);
  const out = await cdp.send("Runtime.evaluate", {
    expression: `(function(){
      var sec = document.querySelector('#sec-a14');
      return JSON.stringify({
        hasSec: !!sec,
        recBox: !!document.querySelector('#a14rec'),
        secs: document.querySelectorAll('.rsec').length,
        kv: document.querySelectorAll('#a14rec .a14kv').length,
        tables: document.querySelectorAll('#a14rec table').length,
        pres: document.querySelectorAll('#a14rec pre').length,
        empty: (document.querySelector('#a14rec .a14empty')||{}).textContent||'',
        text: sec ? sec.innerText.slice(0, 1200) : '',
        height: Math.max(document.documentElement.scrollHeight, document.body.scrollHeight)
      });
    })()`,
    returnByValue: true,
  });
  let info = {};
  try { info = JSON.parse(out.result.value); } catch (e) { info = { error: "解析失败" }; }
  info.console_errors = logs;
  console.log(JSON.stringify(info, null, 2));
  try { ws.close(); } catch (e) { }
  process.exit(0);
})().catch((e) => {
  console.error("探针失败：" + (e && e.message));
  process.exit(1);
});
