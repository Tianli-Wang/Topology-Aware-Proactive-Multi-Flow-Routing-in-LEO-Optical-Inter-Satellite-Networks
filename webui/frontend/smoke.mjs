/** 浏览器验收：独立临时数据目录、随机本机端口，只启动双流 CPU 模板。 */
import { chromium } from "playwright-core";
import { spawn } from "node:child_process";
import { mkdtemp } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { once } from "node:events";
import { fileURLToPath } from "node:url";
const root = fileURLToPath(new URL("../../", import.meta.url));
const data = await mkdtemp(path.join(os.tmpdir(), "rlstudio-"));
const server = spawn(
  process.env.PYTHON || "python",
  [
    "-m",
    "uvicorn",
    "webui.backend.main:app",
    "--host",
    "127.0.0.1",
    "--port",
    "0",
  ],
  {
    cwd: root,
    env: {
      ...process.env,
      RL_STUDIO_DATA: data,
      PYTHONPATH: path.join(root, "src") + path.delimiter + root,
    },
    windowsHide: true,
  },
);
let browser;
try {
  const url = await new Promise((resolve, reject) => {
    server.stderr.on("data", (d) => {
      const m = d.toString().match(/http:\/\/127\.0\.0\.1:\d+/);
      if (m) resolve(m[0]);
    });
    server.once("exit", (code) => reject(Error("服务退出 " + code)));
  });
  browser = await chromium.launch({
    channel: process.platform === "win32" ? "msedge" : "chrome",
    headless: true,
  });
  const page = await browser.newPage();
  const phases = new Set();
  page.on("websocket", (socket) =>
    socket.on("framereceived", (frame) => {
      const event = JSON.parse(frame.payload.toString());
      phases.add(event.event);
    }),
  );
  await page.goto(url);
  await page
    .getByRole("button", { name: "New Experiment", exact: true })
    .click();
  // 验收固定使用双流场景，避免随工作台的默认模板启动大规模训练。
  await page
    .getByLabel("配置模板", { exact: true })
    .selectOption("v12_gate2_two_flow");
  await page.getByLabel("updates", { exact: true }).fill("2");
  await page.getByLabel("rollout_steps", { exact: true }).fill("4");
  await page.getByRole("button", { name: "创建并启动实验" }).click();
  await page.getByRole("heading", { name: "Training Monitor" }).waitFor();
  await page.reload();
  await page
    .getByText("COMPLETED", { exact: true })
    .first()
    .waitFor({ timeout: 90000 });
  for (const name of [
    "rollout_started",
    "ppo_started",
    "epoch_completed",
    "update_completed",
  ]) {
    if (!phases.has(name)) throw Error("缺失 WebSocket 事件 " + name);
  }
  await page
    .getByRole("button", { name: "Baseline Comparison", exact: true })
    .click();
  await page.getByRole("button", { name: "与 BTRDR-Rand 配对评估" }).click();
  await page
    .getByRole("heading", { name: /COMPLETED ·/ })
    .waitFor({ timeout: 90000 });
  console.log("浏览器真实训练、刷新恢复、配对评估通过。实验目录", data);
} finally {
  await browser?.close();
  server.kill();
}
