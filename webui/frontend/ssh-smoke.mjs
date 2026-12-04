/** 从已启动的本机工作台切换目标，提交一个两轮 CPU 双流实验并核实数据归属。 */
import assert from "node:assert/strict";
import { chromium } from "playwright-core";

const base = process.env.STUDIO_URL || "http://127.0.0.1:8000";
const browser = await chromium.launch({
  channel: process.platform === "win32" ? "msedge" : "chrome",
  headless: true,
});
try {
  const page = await browser.newPage();
  const frames = [];
  page.on("websocket", (socket) => {
    if (socket.url().includes("/ws/ssh/remote/runs/"))
      socket.on("framereceived", (frame) =>
        frames.push(JSON.parse(frame.payload.toString())),
      );
  });
  await page.goto(base);
  await page.getByLabel("运行目标").selectOption("asus-server");
  await page.getByText("SSH 已连接", { exact: true }).waitFor();
  await page
    .getByRole("button", { name: "New Experiment", exact: true })
    .click();
  // 验收固定使用双流场景，避免随工作台的默认模板启动大规模训练。
  await page
    .getByLabel("配置模板", { exact: true })
    .selectOption("v12_gate2_two_flow");
  const name = "SSH CPU 双流验收 " + new Date().toISOString();
  await page.getByLabel("experiment_name", { exact: true }).fill(name);
  await page.getByLabel("updates", { exact: true }).fill("2");
  await page.getByLabel("rollout_steps", { exact: true }).fill("4");
  await page
    .locator("label")
    .filter({ hasText: /^device/ })
    .locator("select")
    .selectOption("cpu");
  await page.getByRole("button", { name: "创建并启动实验" }).click();
  await page
    .getByText("COMPLETED", { exact: true })
    .first()
    .waitFor({ timeout: 120000 });
  async function read(path) {
    const r = await page.request.get(base + path);
    assert(r.ok());
    return r.json();
  }
  const run = (await read("/api/ssh/remote/runs")).find((r) => r.name === name);
  assert.equal(run.status, "COMPLETED");
  assert(!(await read("/api/runs")).some((r) => r.id === run.id));
  const rows = await read("/api/ssh/remote/runs/" + run.id + "/metrics");
  const updates = rows.filter((r) => r.event === "update_completed");
  assert.equal(updates.at(-1).environment_steps, 8);
  // 轮询的任务状态可能早于最后一个 WebSocket 帧；只等待事件到齐，不修改任务。
  const limit = Date.now() + 10000;
  while (
    !frames.some((f) => f.event === "run_completed" && f.run_id === run.id) &&
    Date.now() < limit
  )
    await new Promise((resolve) => setTimeout(resolve, 100));
  for (const update of updates)
    assert.deepEqual(
      frames.find(
        (f) =>
          f.run_id === run.id &&
          f.event === "update_completed" &&
          f.update === update.update,
      )?.metrics,
      update.metrics,
    );
  console.log(
    JSON.stringify({
      run_id: run.id,
      status: run.status,
      environment_steps: 8,
      output: run.output_directory,
    }),
  );
} finally {
  await browser.close();
}
