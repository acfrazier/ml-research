"""Live OpenAI-Compatible HTTP Server for Physically Compacted `Qwen4-LeafCoder` (Stage 12B).

Zero extra dependencies beyond Python stdlib + `mtplx` / `mlx_lm`.
Run with `/opt/homebrew/var/mtplx/venv-3.1.0/bin/python`:
    MTPLX_FUSED_GATE_UP=0 PYTHONPATH=src /opt/homebrew/var/mtplx/venv-3.1.0/bin/python \
        src/ml_research/leaf_agent/serve_leaf_agent.py \
        --model artifacts/qwen4_leaf_coder --port 8099

Exposes:
  - GET  /health
  - GET  /v1/models
  - POST /v1/chat/completions  (supports `messages`, `tools`, `max_tokens`, `temperature`)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

os.environ.setdefault("MTPLX_FUSED_GATE_UP", "0")

import mlx.core as mx
from mlx_lm import generate
from mlx_lm.sample_utils import make_sampler
from mtplx import runtime as mtplx_runtime


def _parse_tool_calls_from_text(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract BOTH JSON `<tool_call>{...}</tool_call>` and Qwen4 XML `<function=name>` blocks."""
    calls: list[dict[str, Any]] = []
    pattern_json = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", flags=re.DOTALL)
    for idx, m in enumerate(pattern_json.finditer(text), start=1):
        raw = m.group(1)
        try:
            obj = json.loads(raw)
            name = str(obj.get("name", ""))
            args = obj.get("arguments", {})
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            if name:
                calls.append({
                    "id": f"call_leaf_{idx}",
                    "type": "function",
                    "function": {"name": name, "arguments": args},
                })
        except Exception:
            continue
    cleaned = pattern_json.sub("", text).strip()
    if not calls:
        pattern_xml = re.compile(r"<function=([a-zA-Z0-9_\-]+)>(.*?)</function>", flags=re.DOTALL)
        for idx, m in enumerate(pattern_xml.finditer(text), start=1):
            name = m.group(1).strip()
            args_dict: dict[str, Any] = {}
            for pm in re.finditer(r"<parameter=([a-zA-Z0-9_\-]+)>(.*?)</parameter>", m.group(2), flags=re.DOTALL):
                args_dict[pm.group(1).strip()] = pm.group(2).strip()
            calls.append({
                "id": f"call_leaf_{idx}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args_dict, ensure_ascii=False)},
            })
        if calls:
            cleaned = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.DOTALL).strip()
            cleaned = pattern_xml.sub("", cleaned).strip()
    return cleaned, calls


def make_handler(model, tok, model_id: str):
    class LeafAgentHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model": model_id})
            elif self.path == "/v1/models":
                self._send_json(
                    200,
                    {"object": "list", "data": [{"id": model_id, "object": "model", "owned_by": "ml-research"}]},
                )
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            messages = req.get("messages") or []
            tools = req.get("tools")
            max_tokens = int(req.get("max_tokens", 1024))
            temp = float(req.get("temperature", 0.0))

            kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if tools:
                kwargs["tools"] = tools
            try:
                prompt = tok.apply_chat_template(messages, enable_thinking=False, **kwargs)
            except TypeError:
                prompt = tok.apply_chat_template(messages, **kwargs)

            t0 = time.monotonic()
            sampler = make_sampler(temp=temp)
            out = generate(model, tok, prompt=prompt, max_tokens=max_tokens, sampler=sampler, verbose=False)
            wall = max(time.monotonic() - t0, 1e-6)
            out_clean = out.split("<|im_end|>")[0].split("<|endoftext|>")[0]
            out_clean = re.sub(r"<think>.*?</think>", "", out_clean, flags=re.DOTALL).strip()
            content, tool_calls = _parse_tool_calls_from_text(out_clean)
            n_out = len(tok.encode(out_clean, add_special_tokens=False))
            msg_obj: dict[str, Any] = {"role": "assistant", "content": content or None}
            if tool_calls:
                msg_obj["tool_calls"] = tool_calls

            self._send_json(
                200,
                {
                    "id": f"chatcmpl-leaf-{int(time.time()*1000)}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": msg_obj,
                            "finish_reason": "tool_calls" if tool_calls else "stop",
                        }
                    ],
                    "usage": {
                        "completion_tokens": n_out,
                        "tokens_per_sec": round(n_out / wall, 2),
                        "wall_s": round(wall, 3),
                    },
                },
            )

        def log_message(self, fmt: str, *args) -> None:
            print(f"[leaf-server] {self.address_string()} - {fmt % args}", flush=True)

    return LeafAgentHandler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to compacted Qwen4-LeafCoder MLX checkpoint")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--model-id", default="qwen4-leaf-coder")
    args = ap.parse_args()

    print(f"Loading Qwen4-LeafCoder from {args.model}...", flush=True)
    rt = mtplx_runtime.load(args.model, mtp=False)
    model, tok = rt.model, rt.tokenizer
    for stop_tok in ("<|im_end|>", "<|endoftext|>"):
        sid = tok.convert_tokens_to_ids(stop_tok)
        if isinstance(sid, int) and sid >= 0:
            tok.add_eos_token(stop_tok)
    mx.eval(model.parameters())
    srv = HTTPServer((args.host, args.port), make_handler(model, tok, args.model_id))
    print(f"Serving {args.model_id} at http://{args.host}:{args.port}/v1 (Ctrl+C to stop)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
