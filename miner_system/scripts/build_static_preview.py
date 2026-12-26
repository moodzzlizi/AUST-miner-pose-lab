#!/usr/bin/env python3
"""Build the single-file, non-inferencing course showcase page (离线版demo.html).

It embeds the existing official front-end CSS/JS, the favicon and the frozen model-card
snapshot. The interactive logic is kept, but file selection, drag/drop and API calls
are neutralised so the page can be sent as one HTML file and opened via file://.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FRONTEND = ROOT / "miner_system" / "miner_demo" / "frontend"
MODEL_CARD = ROOT / "miner_system" / "miner_demo" / "model_card.json"
DEFAULT_OUT = ROOT / "离线版demo.html"

PRELUDE = r"""
<script>
/* Static-preview data boundary: only the frozen health/model-card snapshot is visible. */
(function () {
  "use strict";
  window.__STATIC_PREVIEW__ = true;
  window.__STATIC_MODEL_CARD__ = __MODEL_CARD_JSON__;
  var previewHealth = {status: "ok", model_loaded: false, device: null, edition: "static-preview"};
  function jsonResponse(data, status) {
    return new Response(JSON.stringify(data), {
      status: status || 200,
      headers: {"Content-Type": "application/json; charset=utf-8"}
    });
  }
  window.fetch = function (input) {
    var raw = typeof input === "string" ? input : ((input && input.url) || "");
    var pathname = "";
    try { pathname = new URL(raw, document.baseURI).pathname; } catch (err) {}
    // Windows file:// URLs resolve an absolute-looking relative path with the drive prefix
    // (e.g. /D:/api/v1/health); match the API suffix instead of requiring an origin pathname.
    if (pathname.endsWith("/api/v1/health")) return Promise.resolve(jsonResponse(previewHealth));
    if (pathname.endsWith("/api/v1/model-card")) return Promise.resolve(jsonResponse(window.__STATIC_MODEL_CARD__));
    if (pathname.indexOf("/api/v1/analyze/") >= 0) {
      return Promise.resolve(jsonResponse({detail: "静态展示版不支持数据输入和模型推理。"}, 400));
    }
    return Promise.reject(new Error("静态展示版不发起网络请求"));
  };
})();
</script>
""".lstrip()

INSTALLER = r"""
<script>
/* Static-preview UI: same page, but the data-input controls never reach the model path. */
(function () {
  "use strict";
  var NOTICE = "静态展示版：仅展示页面，不支持文件选择、拖拽或模型推理。";
  function byId(id) { return document.getElementById(id); }
  function restoreCopy() {
    var title = byId("dropTitle");
    var hint = byId("fileHint");
    var chosen = byId("fileChosen");
    if (title) title.textContent = "静态展示版 · 不支持数据输入";
    if (hint) hint.textContent = "可浏览页面内容；文件选择、拖拽与推理已禁用";
    if (chosen) chosen.textContent = "无需连接服务，无需 GPU";
    var dz = byId("dropZone");
    if (dz) { dz.setAttribute("aria-disabled", "true"); dz.style.cursor = "not-allowed"; dz.classList.remove("is-dragging"); }
    var file = byId("fileInput");
    if (file) file.disabled = true;
    var analyze = byId("analyzeBtn");
    if (analyze) analyze.disabled = true;
    var privacy = document.querySelector(".upload-panel .privacy");
    if (privacy) privacy.textContent = "● 静态展示版不读取文件、不发送数据，也不进行模型推理。";
  }
  function showNotice() {
    var box = byId("errorBox");
    if (!box) return;
    box.hidden = false;
    box.textContent = NOTICE;
    box.classList.add("static-preview-notice");
    // The notice sits below the buttons, just below the fold at 1440px. Bring it
    // minimally into view once, so a click cannot appear to do nothing.
    var rect = box.getBoundingClientRect();
    if (rect.bottom > window.innerHeight || rect.top < 0) {
      box.scrollIntoView({block: "nearest", behavior: "smooth"});
    }
  }
  function block(ev) {
    ev.preventDefault();
    ev.stopImmediatePropagation();
  }
  function install() {
    restoreCopy();
    var chip = byId("healthChip");
    if (chip) {
      chip.classList.remove("chip-idle");
      chip.classList.add("chip-ok");
      chip.textContent = "静态展示版 · 不进行推理";
    }
    document.querySelectorAll(".mode-tab").forEach(function (btn) {
      btn.addEventListener("click", function () { setTimeout(restoreCopy, 0); });
    });
    var clear = byId("clearBtn");
    if (clear) clear.addEventListener("click", function () { setTimeout(restoreCopy, 0); });
    var dz = byId("dropZone");
    if (dz) {
      ["dragenter", "dragover", "dragleave", "drop"].forEach(function (name) {
        dz.addEventListener(name, function (ev) { block(ev); showNotice(); restoreCopy(); }, true);
      });
      dz.addEventListener("click", function (ev) { block(ev); showNotice(); }, true);
    }
    var file = byId("fileInput");
    if (file) {
      file.addEventListener("click", function (ev) { block(ev); showNotice(); }, true);
      file.addEventListener("change", function (ev) { block(ev); showNotice(); restoreCopy(); }, true);
    }
    window.addEventListener("dragover", function (ev) { ev.preventDefault(); }, true);
    window.addEventListener("drop", function (ev) { ev.preventDefault(); }, true);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", function () { setTimeout(install, 0); });
  else setTimeout(install, 0);
})();
</script>
""".lstrip()

EXTRA_CSS = """
/* static-preview-only affordance: keep the official colours/layout */
html[data-static-preview="true"] #dropZone { cursor: not-allowed; }
html[data-static-preview="true"] #errorBox.static-preview-notice { opacity: .95; }
"""


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def inline_css(path: Path) -> str:
    text = read(path)
    if "</style" in text.lower():
        raise ValueError(f"CSS contains a closing style tag: {path}")
    return f"<style data-inline-source=\"{path.name}\">\n{text}\n</style>"


def inline_js(text: str, label: str) -> str:
    if "</script" in text.lower():
        raise ValueError(f"JS contains a closing script tag: {label}")
    return f"<script data-inline-source=\"{label}\">\n{text}\n</script>"


def build(out: Path) -> None:
    html = read(FRONTEND / "index.html")
    card = json.loads(read(MODEL_CARD))
    card_json = json.dumps(card, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    prelude = PRELUDE.replace("__MODEL_CARD_JSON__", card_json)

    favicon = base64.b64encode((FRONTEND / "favicon.svg").read_bytes()).decode("ascii")
    head_assets = "\n".join([
        f'  <link rel="icon" href="data:image/svg+xml;base64,{favicon}" type="image/svg+xml">',
        "  " + inline_css(FRONTEND / "styles.css").replace("\n", "\n  "),
        "  " + inline_css(FRONTEND / "site.css").replace("\n", "\n  "),
        "  <style data-inline-source=\"static-preview.css\">",
        EXTRA_CSS.rstrip(),
        "  </style>",
        "  <script data-inline-source=\"static-preview-prelude.js\">",
        "  " + prelude.split("<script>", 1)[1].rsplit("</script>", 1)[0].strip().replace("\n", "\n  "),
        "  </script>",
    ])
    old_head = "\n".join([
        "  <link rel=\"icon\" href=\"/static/favicon.svg\" type=\"image/svg+xml\">",
        "  <link rel=\"stylesheet\" href=\"/static/styles.css\">",
        "  <link rel=\"stylesheet\" href=\"/static/site.css\">",
        "  <script src=\"/static/app.js\" defer></script>",
        "  <script src=\"/static/site.js\" defer></script>",
    ])
    if old_head not in html:
        raise ValueError("Could not find the five original head asset tags")
    html = html.replace(old_head, head_assets, 1)
    html = html.replace('<html lang="zh-CN">', '<html lang="zh-CN" data-static-preview="true">', 1)
    html = html.replace('<meta name="description" content="矿工姿态与行为识别：照片用单帧 MLP，视频用 STGCN 时序模型。官网式课程设计演示。">',
                        '<meta name="description" content="矿工姿态与行为识别：单文件静态展示版，不接收文件、不连接推理服务。">', 1)
    html = html.replace("<title>矿工姿态与行为识别 · MINER POSE LAB</title>",
                        "<title>矿工姿态与行为识别 · MINER POSE LAB（离线展示版）</title>", 1)

    # The download button in a single-file page points to the real public Release, not to /static.
    html = html.replace(
        '<a id="downloadLink" class="btn btn-primary download-btn" href="/static/downloads/miner_demo_offline_20261225.zip" download>下载离线软件包 <span aria-hidden="true">↓</span></a>',
        '<a id="downloadLink" class="btn btn-primary download-btn" href="https://github.com/moodzzlizi/AUST-miner-pose-lab/releases/tag/v1.1.0" target="_blank" rel="noopener noreferrer">在 GitHub 查看软件包 <span aria-hidden="true">↗</span></a>',
        1,
    )
    html = html.replace('<b id="downloadSize">约 324 MiB</b>', '<b id="downloadSize">v1.1.0 · 约 323.7 MiB</b>', 1)

    # app.js and site.js run after the parsed DOM; keep their original execution order.
    inline_runtime = "\n".join([
        "  " + inline_js(read(FRONTEND / "app.js"), "app.js"),
        "  " + inline_js(read(FRONTEND / "site.js"), "site.js"),
        "  " + inline_js(INSTALLER.split("<script>", 1)[1].rsplit("</script>", 1)[0].strip(), "static-preview-installer.js"),
    ])
    if "</body>" not in html:
        raise ValueError("No closing body tag in index.html")
    html = html.replace("</body>", inline_runtime + "\n</body>", 1)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8", newline="\n")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(json.dumps({"output": str(out), "bytes": out.stat().st_size, "sha256": digest, "source_model_card": str(MODEL_CARD)}, ensure_ascii=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    build(args.output)


if __name__ == "__main__":
    main()
