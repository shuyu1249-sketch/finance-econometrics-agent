/**
 * A13 结果页「交互功能」真实点击检查（Edge headless + CDP）。
 *
 * 做法：打开真实结果页 → 先给页面装几个探针（记录 createObjectURL / print /
 * clipboard.writeText 的调用次数）→ 用真实的 click() 点按钮 → 断言 DOM 真的变了。
 *
 * 只做点击与观察，不注入任何结果数据。
 *
 * 用法：
 *   node tools/a13_ui_check.js --base http://127.0.0.1:8011 --token <token> \
 *        --hash "#/result/EXP20261221-0003" --cdp 9333 [--wait 3000]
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
const HASH = String(arg("hash", "#/result"));
const CDP_PORT = parseInt(arg("cdp", process.env.CDP_PORT || "9333"), 10);
const WAIT = parseInt(arg("wait", "3000"), 10);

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
      const msg = JSON.parse(ev.data);
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        msg.error ? reject(new Error(JSON.stringify(msg.error))) : resolve(msg.result);
      }
    });
  }
  send(method, params = {}) {
    const id = ++this.id;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
}

async function waitLoad(cdp, timeout) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeout) {
    const r = await cdp.send("Runtime.evaluate", { expression: "document.readyState", returnByValue: true });
    if (r.result && r.result.value === "complete") return;
    await sleep(150);
  }
}

(async () => {
  const target = await newTarget();
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((res, rej) => {
    ws.addEventListener("open", res);
    ws.addEventListener("error", () => rej(new Error("WS 连接失败")));
  });
  const cdp = new CDP(ws);
  await cdp.send("Page.enable");
  await cdp.send("Runtime.enable");
  await cdp.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 1000, deviceScaleFactor: 1, mobile: false });
  if (TOKEN) {
    await cdp.send("Page.addScriptToEvaluateOnNewDocument", {
      source: `try{localStorage.setItem("fma.user_token", ${JSON.stringify(TOKEN)});}catch(e){}`,
    });
  }
  await cdp.send("Page.navigate", { url: BASE + "/" + HASH });
  await waitLoad(cdp, 20000);
  await sleep(WAIT);

  const ev = async (expression) => {
    const r = await cdp.send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
    if (r.exceptionDetails) throw new Error("页面脚本异常：" + JSON.stringify(r.exceptionDetails).slice(0, 200));
    return r.result ? r.result.value : undefined;
  };

  const out = { checks: [] };
  const rec = (name, ok, detail) => out.checks.push({ name, ok: !!ok, detail: String(detail === undefined ? "" : detail) });

  /* 探针：记录下载 / 打印 / 复制 是否真的被调用 */
  await ev(`(function(){
    window.__a13 = {objs:0, prints:0, clips:0, errs:[]};
    var co = URL.createObjectURL.bind(URL);
    URL.createObjectURL = function(b){ window.__a13.objs++; return co(b); };
    window.print = function(){ window.__a13.prints++; };
    try{ Object.defineProperty(navigator, "clipboard", {configurable:true, value:{ writeText: function(){ window.__a13.clips++; return Promise.resolve(); } }}); }catch(e){}
    window.addEventListener("error", function(e){ window.__a13.errs.push(String(e.message)); });
    return "ok";
  })()`);

  rec("页面加载出结果页 hero", await ev(`!!document.querySelector(".rhero")`));
  rec("有模型标签页", await ev(`document.querySelectorAll(".rtab").length`), await ev(`document.querySelectorAll(".rtab").length`));

  /* 1. 展开 / 收起全部 */
  const detBefore = await ev(`document.querySelectorAll("details[open]").length`);
  await ev(`document.querySelector('[data-act="rOpenAll"]').click()`);
  await sleep(400);
  const detOpen = await ev(`document.querySelectorAll("details[open]").length`);
  await ev(`document.querySelector('[data-act="rCloseAll"]').click()`);
  await sleep(400);
  const detClose = await ev(`document.querySelectorAll("details[open]").length`);
  rec("「展开全部」把折叠块展开", detOpen > detBefore, `before=${detBefore} after=${detOpen}`);
  rec("「收起全部」把折叠块收起", detClose < detOpen, `after=${detClose}`);

  /* 2. 代码尝试切换（>=2 次执行时才有意义） */
  const chips = await ev(`document.querySelectorAll('[data-act="rAttempt"]').length`);
  rec("代码区有尝试切换 chips", chips >= 1, `chips=${chips}`);
  if (chips >= 2) {
    const pick = async (i) => {
      await ev(`document.querySelectorAll('[data-act="rAttempt"]')[${i}].click()`);
      await sleep(300);
      return await ev(`(document.querySelector(".codebox")||{}).textContent||""`);
    };
    const c0 = await pick(0);
    const c1 = await pick(1);
    rec("切换尝试后代码内容真的变了", c0 && c1 && c0 !== c1, `len0=${(c0 || "").length} len1=${(c1 || "").length}`);
    rec("当前选中 chip 有 on 标记", await ev(`!!document.querySelector('[data-act="rAttempt"].on')`));
  }

  /* 3. A12 只看失败项过滤 */
  const rowsAll = await ev(`document.querySelectorAll("#sec-a12 .vtbl tbody tr").length`);
  const hasFilter = await ev(`!!document.querySelector('[data-act="rOnlyFail"]')`);
  if (hasFilter) {
    await ev(`document.querySelector('[data-act="rOnlyFail"]').click()`);
    await sleep(400);
    const rowsFail = await ev(`document.querySelectorAll("#sec-a12 .vtbl tbody tr").length`);
    const txt = await ev(`document.querySelector("#sec-a12 .rsec-h .r button").textContent`);
    rec("「只看失败项」改变了表格行数", rowsFail !== rowsAll, `all=${rowsAll} fail=${rowsFail}`);
    rec("过滤后按钮文案切换", /全部/.test(String(txt)), txt);
    await ev(`document.querySelector('[data-act="rOnlyFail"]').click()`);
    await sleep(300);
  } else {
    rec("A12 报告存在且有过滤按钮", false, "没有找到 rOnlyFail");
  }

  /* 4. 复制代码 / 复制日志 */
  await ev(`(document.querySelector('[data-act="copyCode"]')||{click:function(){}}).click()`);
  await sleep(300);
  rec("「复制代码」调用了剪贴板", await ev(`window.__a13.clips`) >= 1, `clips=${await ev(`window.__a13.clips`)}`);
  await ev(`(document.querySelector('[data-act="rCopy"]')||{click:function(){}}).click()`);
  await sleep(300);
  rec("「复制 stdout」调用了剪贴板", await ev(`window.__a13.clips`) >= 2, `clips=${await ev(`window.__a13.clips`)}`);

  /* 5. 下载代码 / 下载日志 / 导出 JSON */
  await ev(`(document.querySelector('[data-act="dlCode"]')||{click:function(){}}).click()`);
  await sleep(300);
  const n1 = await ev(`window.__a13.objs`);
  await ev(`(document.querySelector('[data-act="rDl"]')||{click:function(){}}).click()`);
  await sleep(300);
  const n2 = await ev(`window.__a13.objs`);
  rec("「下载代码」生成了真实 Blob", n1 >= 1, `objs=${n1}`);
  rec("「下载日志」生成了真实 Blob", n2 >= 2, `objs=${n2}`);
  await ev(`document.querySelector('[data-act="rExport"]').click()`);
  await sleep(400);
  rec("「导出结果 JSON」生成了 Blob", await ev(`window.__a13.objs`) >= n2 + 1, `objs=${await ev(`window.__a13.objs`)}`);

  /* 6. 打印 */
  await ev(`document.querySelector('[data-act="rPrint"]').click()`);
  await sleep(400);
  rec("「打印 / PDF」调用了 window.print", await ev(`window.__a13.prints`) >= 1, `prints=${await ev(`window.__a13.prints`)}`);

  /* 7. 切换模型（多模型任务） */
  const tabs = await ev(`document.querySelectorAll('[data-act="rModel"]').length`);
  if (tabs >= 2) {
    const name1 = await ev(`document.querySelector(".rmodel-h h2").textContent`);
    await ev(`document.querySelectorAll('[data-act="rModel"]')[1].click()`);
    await sleep(600);
    const name2 = await ev(`document.querySelector(".rmodel-h h2").textContent`);
    rec("切换模型后模型区标题变化（结果不串位）", name1 !== name2, `${name1} -> ${name2}`);
  }

  rec("页面没有脚本报错", (await ev(`window.__a13.errs.length`)) === 0, JSON.stringify(await ev(`window.__a13.errs`)));
  rec("刷新按钮存在且有绑定", await ev(`!!document.querySelector('[data-act="rReload"]')`));

  try { ws.close(); } catch (e) {}
  console.log(JSON.stringify(out));
  process.exit(0);
})().catch((e) => {
  console.error("交互检查失败：" + (e && e.message));
  process.exit(1);
});
