#!/usr/bin/env python3
"""本地 Markdown 浏览服务：支持 LaTeX（KaTeX）与 results/ 内嵌图片。"""

from __future__ import annotations

import argparse
import html
import mimetypes
import socket
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse

ROOT = Path(__file__).resolve().parent.parent

app = FastAPI(title="ising Markdown Viewer", docs_url=None, redoc_url=None)


def _safe_path(rel: str) -> Path:
    rel = rel.lstrip("/")
    target = (ROOT / rel).resolve()
    if not str(target).startswith(str(ROOT.resolve())):
        raise HTTPException(status_code=403, detail="path outside project root")
    return target


def _collect_markdown() -> list[str]:
    files: list[str] = []
    for path in sorted(ROOT.rglob("*.md")):
        if any(part.startswith(".") for part in path.relative_to(ROOT).parts):
            continue
        files.append(path.relative_to(ROOT).as_posix())
    return files


VIEWER_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Markdown Viewer</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
  <style>
    :root {
      color-scheme: light dark;
      --bg: #0f1117;
      --panel: #171a22;
      --text: #e6e6e6;
      --muted: #9aa0aa;
      --accent: #6ea8fe;
      --border: #2a3140;
    }
    @media (prefers-color-scheme: light) {
      :root {
        --bg: #f6f8fa;
        --panel: #ffffff;
        --text: #1f2328;
        --muted: #656d76;
        --accent: #0969da;
        --border: #d0d7de;
      }
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.6;
    }
    header {
      display: flex;
      align-items: center;
      gap: 12px;
      padding: 12px 20px;
      border-bottom: 1px solid var(--border);
      background: var(--panel);
      position: sticky;
      top: 0;
      z-index: 10;
    }
    header h1 { font-size: 16px; margin: 0; font-weight: 600; }
    header select {
      flex: 1;
      max-width: 520px;
      padding: 8px 10px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--text);
    }
    header a { color: var(--accent); text-decoration: none; font-size: 14px; }
    .layout {
      display: grid;
      grid-template-columns: 280px 1fr;
      min-height: calc(100vh - 53px);
    }
    aside {
      border-right: 1px solid var(--border);
      background: var(--panel);
      overflow: auto;
      padding: 12px 0;
    }
    aside ul { list-style: none; margin: 0; padding: 0; }
    aside li a {
      display: block;
      padding: 6px 16px;
      color: var(--text);
      text-decoration: none;
      font-size: 14px;
      word-break: break-all;
    }
    aside li a:hover, aside li a.active { background: rgba(110, 168, 254, 0.12); color: var(--accent); }
    main {
      overflow: auto;
      padding: 28px 40px 80px;
    }
    .content {
      max-width: 920px;
      margin: 0 auto;
    }
    .content h1, .content h2, .content h3, .content h4 { margin-top: 1.4em; }
    .content pre {
      background: rgba(127,127,127,0.12);
      padding: 14px;
      border-radius: 8px;
      overflow: auto;
    }
    .content code {
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.92em;
    }
    .content :not(pre) > code {
      background: rgba(127,127,127,0.15);
      padding: 0.15em 0.35em;
      border-radius: 4px;
    }
    .content table { border-collapse: collapse; width: 100%; margin: 1em 0; }
    .content th, .content td {
      border: 1px solid var(--border);
      padding: 8px 10px;
      text-align: left;
    }
    .content img { max-width: 100%; border-radius: 8px; border: 1px solid var(--border); }
    .content blockquote {
      margin: 1em 0;
      padding: 0.2em 1em;
      border-left: 4px solid var(--accent);
      color: var(--muted);
    }
    .katex-display { overflow-x: auto; overflow-y: hidden; }
    .status { color: var(--muted); font-size: 14px; }
    @media (max-width: 900px) {
      .layout { grid-template-columns: 1fr; }
      aside { display: none; }
      main { padding: 20px 16px 60px; }
    }
  </style>
</head>
<body>
  <header>
    <h1>ising Markdown</h1>
    <select id="fileSelect"></select>
    <a id="rawLink" href="#" target="_blank">原始 .md</a>
  </header>
  <div class="layout">
    <aside><ul id="fileList"></ul></aside>
    <main>
      <div class="content" id="content"><p class="status">加载中…</p></div>
    </main>
  </div>
  <script src="https://cdn.jsdelivr.net/npm/marked@12.0.2/marked.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
  <script>
    const params = new URLSearchParams(location.search);
    let currentPath = params.get("path") || "";

    function dirname(path) {
      const i = path.lastIndexOf("/");
      return i >= 0 ? path.slice(0, i) : "";
    }

    function resolveHref(baseDir, href) {
      if (!href || /^https?:\\/\\//.test(href) || href.startsWith("#")) return href;
      const parts = (baseDir ? baseDir + "/" + href : href).split("/");
      const out = [];
      for (const p of parts) {
        if (!p || p === ".") continue;
        if (p === "..") out.pop();
        else out.push(p);
      }
      return "/asset/" + out.join("/");
    }

    function protectMath(text) {
      const store = [];
      const push = (m) => {
        const key = "%%MATH" + store.length + "%%";
        store.push(m);
        return key;
      };
      text = text.replace(/\\$\\$([\\s\\S]+?)\\$\\$/g, (m) => push(m));
      text = text.replace(/\\$([^\\$\\n]+?)\\$/g, (m) => push(m));
      return { text, store };
    }

    function restoreMath(text, store) {
      store.forEach((m, i) => {
        text = text.split("%%MATH" + i + "%%").join(m);
      });
      return text;
    }

    async function loadFiles() {
      const res = await fetch("/api/files");
      const files = await res.json();
      const select = document.getElementById("fileSelect");
      const list = document.getElementById("fileList");
      select.innerHTML = "";
      list.innerHTML = "";
      if (!currentPath && files.length) currentPath = files[0];
      for (const f of files) {
        const opt = document.createElement("option");
        opt.value = f;
        opt.textContent = f;
        if (f === currentPath) opt.selected = true;
        select.appendChild(opt);

        const li = document.createElement("li");
        const a = document.createElement("a");
        a.href = "/?path=" + encodeURIComponent(f);
        a.textContent = f;
        if (f === currentPath) a.classList.add("active");
        li.appendChild(a);
        list.appendChild(li);
      }
      select.onchange = () => navigate(select.value);
    }

    function navigate(path) {
      currentPath = path;
      history.replaceState(null, "", "/?path=" + encodeURIComponent(path));
      loadFiles().then(renderCurrent);
    }

    async function renderCurrent() {
      const content = document.getElementById("content");
      const rawLink = document.getElementById("rawLink");
      if (!currentPath) {
        content.innerHTML = "<p class=\\"status\\">未找到 Markdown 文件。</p>";
        return;
      }
      rawLink.href = "/raw/" + currentPath;
      content.innerHTML = "<p class=\\"status\\">渲染中…</p>";
      const res = await fetch("/raw/" + currentPath);
      const md = await res.text();
      const baseDir = dirname(currentPath);
      const { text, store } = protectMath(md);
      let html = marked.parse(text, { mangle: false, headerIds: false });
      html = restoreMath(html, store);
      content.innerHTML = html;
      content.querySelectorAll("a").forEach((a) => {
        const href = a.getAttribute("href");
        if (href && href.endsWith(".md")) {
          const rel = href.startsWith("/") ? href.slice(1) : (baseDir ? baseDir + "/" + href : href);
          a.href = "/?path=" + encodeURIComponent(rel.replace(/\\/+/g, "/"));
        } else if (href && !/^https?:\\/\\//.test(href) && !href.startsWith("#")) {
          a.href = resolveHref(baseDir, href);
        }
      });
      content.querySelectorAll("img").forEach((img) => {
        const src = img.getAttribute("src");
        if (src && !/^https?:\\/\\//.test(src)) {
          img.src = resolveHref(baseDir, src);
        }
      });
      renderMathInElement(content, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "$", right: "$", display: false },
        ],
        throwOnError: false,
      });
    }

    loadFiles().then(renderCurrent);
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(VIEWER_HTML)


@app.get("/api/files")
def list_files() -> list[str]:
    return _collect_markdown()


@app.get("/raw/{file_path:path}")
def raw_markdown(file_path: str) -> PlainTextResponse:
    path = _safe_path(file_path)
    if not path.is_file() or path.suffix.lower() != ".md":
        raise HTTPException(status_code=404, detail="markdown not found")
    return PlainTextResponse(path.read_text(encoding="utf-8"))


@app.get("/asset/{asset_path:path}")
def serve_asset(asset_path: str) -> FileResponse:
    path = _safe_path(asset_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="asset not found")
    media = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
    return FileResponse(path, media_type=media)


def main() -> None:
    parser = argparse.ArgumentParser(description="Markdown 浏览服务（LaTeX via KaTeX）")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址")
    parser.add_argument("--port", type=int, default=8765, help="端口")
    args = parser.parse_args()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((args.host, args.port))
    print(f"[md_server] http://{args.host}:{args.port}/")
    print(f"[md_server] 项目根目录: {ROOT}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
