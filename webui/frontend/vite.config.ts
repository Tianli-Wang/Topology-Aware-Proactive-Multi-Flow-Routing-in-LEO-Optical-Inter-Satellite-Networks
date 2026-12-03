import { defineConfig } from "vite";
import tailwind from "@tailwindcss/vite";
// 开发时统一代理训练 API 与事件流，浏览器始终使用同源连接。
export default defineConfig({
  plugins: [tailwind()],
  server: {
    host: "127.0.0.1",
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/ws": { target: "ws://127.0.0.1:8000", ws: true },
    },
  },
});
