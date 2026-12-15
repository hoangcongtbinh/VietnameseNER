from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import sys
from threading import Lock
from typing import Any
from urllib.parse import urlsplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from seqeval.scheme import Entities, IOB2

from src.models.bilstm_crf import BiLSTMCRFPredictor


DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "bilstm_crf" / "best.pt"
MAX_BODY_BYTES = 64 * 1024
MAX_TEXT_CHARS = 5000

PAGE = """<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="dark">
  <title>VietnameseNER · Local Lab</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #101916;
      --panel: #18231f;
      --panel-raised: #202d28;
      --ink: #edf4ee;
      --muted: #a7b6ab;
      --line: #33423a;
      --accent: #c9f27a;
      --accent-ink: #172011;
      --blue: #a8d7f0;
      --rose: #ffb8a5;
      --radius: 18px;
      font-family: Inter, "Segoe UI", sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      background:
        radial-gradient(ellipse at 86% 0%, #263b2c 0, transparent 34rem),
        var(--bg);
      color: var(--ink);
    }
    .shell { width: min(1120px, calc(100% - 48px)); margin: 0 auto; }
    header {
      height: 76px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      border-bottom: 1px solid var(--line);
    }
    .brand { display: flex; gap: 12px; align-items: center; font-weight: 700; }
    .mark {
      width: 30px; height: 30px; display: grid; place-items: center;
      color: var(--accent-ink); background: var(--accent); border-radius: 9px;
      font-size: 15px; font-weight: 900;
    }
    .brand small, .local-badge { color: var(--muted); font-size: 12px; }
    .local-badge { display: flex; gap: 8px; align-items: center; }
    .local-badge::before {
      content: ""; width: 7px; height: 7px; border-radius: 50%;
      background: var(--accent); box-shadow: 0 0 12px #c9f27a88;
    }
    main { padding: 58px 0 72px; }
    .intro { max-width: 700px; margin-bottom: 34px; }
    .eyebrow {
      color: var(--accent); font-size: 11px; font-weight: 750;
      letter-spacing: .16em; text-transform: uppercase;
    }
    h1 { margin: 14px 0 12px; font-size: clamp(38px, 6vw, 64px); letter-spacing: -.055em; line-height: 1; }
    .intro p { color: var(--muted); font-size: 16px; line-height: 1.65; margin: 0; }
    .workspace { display: grid; grid-template-columns: minmax(0, .9fr) minmax(0, 1.1fr); gap: 18px; }
    .card {
      min-width: 0; background: var(--panel); border: 1px solid var(--line);
      border-radius: var(--radius); padding: 24px;
    }
    .card-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 20px; }
    h2 { font-size: 16px; margin: 0; letter-spacing: -.01em; }
    .step { color: var(--muted); font-size: 12px; font-variant-numeric: tabular-nums; }
    label { display: block; font-size: 13px; font-weight: 650; margin-bottom: 9px; }
    textarea {
      display: block; width: 100%; min-height: 214px; resize: vertical;
      padding: 15px; border: 1px solid var(--line); border-radius: 12px;
      color: var(--ink); background: #111a16; font: inherit; font-size: 15px;
      line-height: 1.65; outline: none; transition: border-color .16s, box-shadow .16s;
    }
    textarea:focus { border-color: var(--accent); box-shadow: 0 0 0 3px #c9f27a22; }
    .input-meta { display: flex; justify-content: space-between; color: var(--muted); font-size: 11px; margin-top: 9px; }
    .actions { display: flex; align-items: center; gap: 12px; margin-top: 22px; }
    button {
      min-height: 44px; border: 0; border-radius: 10px; padding: 0 17px;
      font: inherit; font-size: 13px; font-weight: 750; cursor: pointer;
      transition: transform .14s, background .14s, opacity .14s;
    }
    button:hover { transform: translateY(-2px); }
    button:active { transform: translateY(0); }
    button:focus-visible { outline: 3px solid var(--blue); outline-offset: 3px; }
    .primary { background: var(--accent); color: var(--accent-ink); }
    .primary:hover { background: #d7f99a; }
    .secondary { color: var(--muted); background: transparent; padding-inline: 8px; }
    button:disabled { opacity: .58; cursor: wait; transform: none; }
    .status { min-height: 20px; color: var(--muted); font-size: 12px; }
    .status.error { color: var(--rose); }
    .result-card { min-height: 365px; }
    .empty {
      min-height: 275px; display: grid; place-items: center; text-align: center;
      color: var(--muted); border: 1px dashed var(--line); border-radius: 12px; padding: 24px;
      line-height: 1.6; font-size: 13px;
    }
    .summary { display: flex; align-items: center; gap: 9px; margin-bottom: 15px; }
    .count {
      color: var(--accent); background: #c9f27a17; border: 1px solid #c9f27a38;
      border-radius: 99px; padding: 5px 9px; font-size: 11px; font-weight: 700;
    }
    .device { color: var(--muted); font-size: 11px; margin-left: auto; }
    .entities { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 22px; }
    .entity {
      display: inline-flex; gap: 8px; align-items: center; padding: 8px 10px;
      background: var(--panel-raised); border: 1px solid var(--line); border-radius: 9px;
      font-size: 13px;
    }
    .entity b { color: var(--blue); font-size: 10px; letter-spacing: .04em; }
    .no-entities { color: var(--muted); font-size: 13px; margin-bottom: 22px; }
    .divider { height: 1px; background: var(--line); margin: 18px 0; }
    .section-label { color: var(--muted); font-size: 10px; font-weight: 750; letter-spacing: .13em; text-transform: uppercase; margin-bottom: 11px; }
    .tokens { display: flex; flex-wrap: wrap; gap: 7px; }
    .token {
      display: inline-flex; align-items: baseline; gap: 6px; padding: 6px 8px;
      border: 1px solid var(--line); border-radius: 7px; background: #111a16;
      font-size: 12px; overflow-wrap: anywhere;
    }
    .token.entity-token { border-color: #9dc9df77; background: #a8d7f012; }
    .token small { color: var(--muted); font: 10px ui-monospace, SFMono-Regular, Consolas, monospace; }
    footer { border-top: 1px solid var(--line); padding: 18px 0 24px; color: var(--muted); font-size: 11px; }
    @media (max-width: 760px) {
      .shell { width: min(100% - 32px, 560px); }
      header { height: 66px; }
      main { padding: 42px 0 48px; }
      .workspace { grid-template-columns: 1fr; }
      .card { padding: 19px; }
      textarea { min-height: 170px; }
      .result-card { min-height: 300px; }
      .empty { min-height: 210px; }
    }
    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after { transition-duration: .01ms !important; scroll-behavior: auto !important; }
    }
  </style>
</head>
<body>
  <header class="shell">
    <div class="brand"><span class="mark">N</span><span>VietnameseNER <small> / LOCAL LAB</small></span></div>
    <div class="local-badge">Chỉ chạy trên máy này</div>
  </header>
  <main class="shell">
    <section class="intro">
      <div class="eyebrow">BiLSTM · CRF · Named entity recognition</div>
      <h1>Thử mô hình NER</h1>
      <p>Nhập văn bản tiếng Việt để xem mô hình tách từ, gán nhãn BIO và nhận diện thực thể.</p>
    </section>
    <section class="workspace" aria-label="Khu vực thử nghiệm mô hình">
      <form class="card" id="predict-form">
        <div class="card-head"><h2>Văn bản đầu vào</h2><span class="step">01 / INPUT</span></div>
        <label for="text-input">Nội dung tiếng Việt</label>
        <textarea id="text-input" name="text" maxlength="5000" placeholder="Ví dụ: Bệnh viện Chợ Rẫy ở Thành phố Hồ Chí Minh tiếp nhận bệnh nhân vào ngày 12/03/2024." required></textarea>
        <div class="input-meta"><span>Tối đa 5.000 ký tự</span><span id="char-count">0 / 5000</span></div>
        <div class="actions">
          <button class="primary" id="submit-button" type="submit">Phân tích văn bản <span aria-hidden="true">→</span></button>
          <button class="secondary" id="clear-button" type="button">Xóa</button>
        </div>
        <p class="status" id="status" role="status" aria-live="polite"></p>
      </form>
      <section class="card result-card" aria-labelledby="result-title">
        <div class="card-head"><h2 id="result-title">Kết quả mô hình</h2><span class="step">02 / OUTPUT</span></div>
        <div id="result" aria-live="polite"><div class="empty">Kết quả dự đoán sẽ hiển thị tại đây sau khi bạn gửi văn bản.</div></div>
      </section>
    </section>
  </main>
  <footer class="shell">VietnameseNER local inference · Văn bản chỉ được xử lý trên máy đang chạy server.</footer>
  <script>
    const form = document.querySelector("#predict-form");
    const input = document.querySelector("#text-input");
    const button = document.querySelector("#submit-button");
    const status = document.querySelector("#status");
    const result = document.querySelector("#result");
    const charCount = document.querySelector("#char-count");

    input.addEventListener("input", () => {
      charCount.textContent = `${input.value.length} / 5000`;
    });

    document.querySelector("#clear-button").addEventListener("click", () => {
      input.value = "";
      charCount.textContent = "0 / 5000";
      status.textContent = "";
      status.className = "status";
      result.innerHTML = '<div class="empty">Kết quả dự đoán sẽ hiển thị tại đây sau khi bạn gửi văn bản.</div>';
      input.focus();
    });

    function appendText(parent, tag, className, text) {
      const element = document.createElement(tag);
      if (className) element.className = className;
      element.textContent = text;
      parent.append(element);
      return element;
    }

    function render(payload) {
      result.replaceChildren();
      const summary = document.createElement("div");
      summary.className = "summary";
      appendText(summary, "span", "count", `${payload.entities.length} thực thể`);
      appendText(summary, "span", "device", `Thiết bị: ${payload.device}`);
      result.append(summary);

      if (payload.entities.length) {
        const entities = document.createElement("div");
        entities.className = "entities";
        for (const entity of payload.entities) {
          const item = document.createElement("span");
          item.className = "entity";
          appendText(item, "span", "", entity.text);
          appendText(item, "b", "", entity.label);
          entities.append(item);
        }
        result.append(entities);
      } else {
        appendText(result, "p", "no-entities", "Không tìm thấy thực thể nào trong văn bản.");
      }

      const divider = document.createElement("div");
      divider.className = "divider";
      result.append(divider);
      appendText(result, "div", "section-label", "Token và nhãn BIO");
      const tokens = document.createElement("div");
      tokens.className = "tokens";
      for (const token of payload.tokens) {
        const chip = document.createElement("span");
        chip.className = token.tag === "O" ? "token" : "token entity-token";
        appendText(chip, "span", "", token.text);
        appendText(chip, "small", "", token.tag);
        tokens.append(chip);
      }
      result.append(tokens);
    }

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      status.className = "status";
      status.textContent = "Đang chạy suy luận…";
      button.disabled = true;
      try {
        const response = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: input.value })
        });
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.error || "Không thể phân tích văn bản.");
        render(payload);
        status.textContent = "Hoàn tất.";
      } catch (error) {
        status.className = "status error";
        status.textContent = error.message || "Không thể kết nối tới server.";
      } finally {
        button.disabled = false;
      }
    });
  </script>
</body>
</html>
"""


class PredictionHandler(BaseHTTPRequestHandler):
    predictor: BiLSTMCRFPredictor
    prediction_lock: Lock
    checkpoint_name: str

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "device": str(self.predictor.device),
                    "checkpoint": self.checkpoint_name,
                },
            )
            return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/api/predict":
            self._send_json(404, {"error": "Not found"})
            return

        raw_length = self.headers.get("Content-Length")
        try:
            content_length = int(raw_length) if raw_length is not None else 0
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length"})
            return

        if content_length <= 0:
            self._send_json(400, {"error": "Request body is required"})
            return
        if content_length > MAX_BODY_BYTES:
            self._send_json(413, {"error": "Request body is too large"})
            return

        try:
            payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": "Request body must be valid UTF-8 JSON"})
            return

        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            self._send_json(400, {"error": "JSON body must contain a text string"})
            return

        text = payload["text"]
        if not text.strip():
            self._send_json(400, {"error": "Text must not be empty"})
            return
        if len(text) > MAX_TEXT_CHARS:
            self._send_json(413, {"error": f"Text must be at most {MAX_TEXT_CHARS} characters"})
            return

        try:
            with self.prediction_lock:
                token_tags = self.predictor.predict(text)
        except (RuntimeError, ValueError, KeyError) as exc:
            self.log_error("Model prediction failed: %s", exc)
            self._send_json(500, {"error": "Model prediction failed; see server terminal"})
            return

        words = [token for token, _ in token_tags]
        tags = [tag for _, tag in token_tags]
        spans = Entities([tags], scheme=IOB2, suffix=False).entities[0] if tags else []
        entities = [
            {
                "text": " ".join(words[span.start : span.end]),
                "label": span.tag,
                "start": span.start,
                "end": span.end,
            }
            for span in spans
        ]
        self._send_json(
            200,
            {
                "device": str(self.predictor.device),
                "tokens": [{"text": word, "tag": tag} for word, tag in token_tags],
                "entities": entities,
            },
        )

    def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        logging.info("%s - %s", self.address_string(), format % args)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local VietnameseNER prediction server")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")

    device = None if args.device == "auto" else args.device
    predictor = BiLSTMCRFPredictor(args.checkpoint, device=device)
    handler = type(
        "ConfiguredPredictionHandler",
        (PredictionHandler,),
        {
            "predictor": predictor,
            "prediction_lock": Lock(),
            "checkpoint_name": args.checkpoint.name,
        },
    )
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    server.daemon_threads = True
    print(f"VietnameseNER server ready at http://127.0.0.1:{args.port}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Device: {predictor.device} — press Ctrl+C to stop")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping VietnameseNER server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
