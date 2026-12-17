#!/usr/bin/env python3
"""Compatibility shim so PolyStrata's own `polystrata.py benchmark` can drive our
qwen4_fast_iq OpenAI server (on port 8081) as if it were a PolyStrata server (port 8080).

Endpoints used by polystrata.py benchmark:
  GET  /health              -> {"service":"strata","loaded":true,...}
  POST /api/models/load     -> {}
  POST /v1/chat/completions -> streamed proxy to our serve.py
  GET  /metrics             -> hardware samples + last request record parsed from our server log
"""
import http.client
import json
import os
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

OUR_HOST, OUR_PORT = "127.0.0.1", 8081
LOG_PATH = os.environ.get("SHIM_ENGINE_LOG", r"C:\Users\Jacob\.polystrata_bench\our_bench_server.err.log")
try:
    import psutil
except Exception as e:
    psutil = None
    print("shim: psutil unavailable:", e, file=sys.stderr)
psutil.cpu_percent(interval=None)

_state = {"offset": 0, "last": {}, "gen": None, "pc": None}
_lock = threading.Lock()


def _sample_hw():
    out = {"gpu_mem_used": 0, "ram_used": 0, "gpu_util": 0.0, "cpu": 0.0}
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2)
        parts = r.stdout.strip().splitlines()[0].split(",")
        out["gpu_mem_used"] = int(float(parts[0]) * 1048576)
        out["gpu_util"] = float(parts[1])
    except Exception:
        pass
    if psutil is not None:
        try:
            vm = psutil.virtual_memory()
            out["ram_used"] = int(vm.total - vm.available)
            out["cpu"] = float(psutil.cpu_percent(interval=0.05))
        except Exception:
            pass
    return out


def _parse_appended(since_offset):
    try:
        with open(LOG_PATH, "r", encoding="utf-8", errors="replace") as f:
            f.seek(since_offset)
            data = f.read()
            new_off = f.tell()
    except OSError:
        return "", since_offset
    return data, new_off


GEN_RE = re.compile(r"\[gen\] stream prompt=(\d+) comp=(\d+) prefill=([\d.]+) tok/s decode=([\d.]+) tok/s accept=([\d.]+)x finish=(\S+)")
PC_RE = re.compile(r"\[prefix-cache\] reused=(\d+) prefilled=(\d+)")


def _update_record(start_offset):
    # Wait briefly for serve.py [gen] and engine [prefix-cache] lines to land.
    deadline = time.time() + 3.0
    data = ""
    off = start_offset
    while time.time() < deadline:
        chunk, off = _parse_appended(start_offset)
        if chunk:
            data = chunk
        gens = list(GEN_RE.finditer(data))
        pcs = list(PC_RE.finditer(data))
        if gens:
            g = gens[-1]
            pcs_after = [m for m in pcs if m.start() >= 0]
            p = pcs_after[-1] if pcs_after else None
            prompt = int(g.group(1))
            comp = int(g.group(2))
            prefill = float(g.group(3))
            decode = float(g.group(4))
            reused = int(p.group(1)) if p else 0
            prefilled = int(p.group(2)) if p else prompt
            prompt_ms = (prefilled / prefill * 1000.0) if (prefill > 0 and prefilled > 0) else 0.0
            rec = {
                "prompt_total": prompt,
                "output_tokens": comp,
                "prompt_read": prefilled,
                "prompt_ms": prompt_ms,
                "decode_tok_s": decode,
                "hit_rate": None,
                "drafts_offered": 0,
                "drafts_accepted": 0,
                "avg_accept": float(g.group(5)),
                "finish": g.group(6),
            }
            with _lock:
                _state["last"] = rec
                _state["offset"] = off
            return rec
        time.sleep(0.05)
    with _lock:
        _state["offset"] = off
    return _state.get("last", {})


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, fmt, *args):
        pass

    def _send_json(self, code, obj):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/health":
            self._send_json(200, {"service": "strata", "loaded": True, "model": "qwen4-iq2s-abl-ours",
                                  "status": "ok"})
        elif path == "/metrics":
            with _lock:
                reqs = [dict(_state["last"])] if _state.get("last") else []
            self._send_json(200, {"hardware": _sample_hw(), "requests": reqs})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        clen = int(self.headers.get("Content-Length", "0") or 0)
        body = self.rfile.read(clen) if clen else b""
        if path == "/api/models/load":
            self._send_json(200, {})
            return
        if path not in ("/v1/chat/completions", "/chat/completions"):
            self._send_json(404, {"error": "not found"})
            return
        # Read current log offset before proxying.
        with _lock:
            try:
                start_offset = os.path.getsize(LOG_PATH)
            except OSError:
                start_offset = 0
        try:
            conn = http.client.HTTPConnection(OUR_HOST, OUR_PORT, timeout=7200)
            hdrs = {"Content-Type": "application/json", "Content-Length": str(len(body))}
            auth = self.headers.get("Authorization")
            if auth:
                hdrs["Authorization"] = auth
            conn.request("POST", path, body=body, headers=hdrs)
            resp = conn.getresponse()
            self.send_response(resp.status)
            hop = {"connection", "transfer-encoding", "content-length", "keep-alive"}
            for k, v in resp.getheaders():
                if k.lower() not in hop:
                    self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            while True:
                chunk = resp.readline()
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    break
            conn.close()
        except Exception as e:
            try:
                self._send_json(502, {"error": str(e)})
            except Exception:
                pass
            return
        _update_record(start_offset)


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    httpd.daemon_threads = True
    print(f"shim listening on http://127.0.0.1:{port} -> our server {OUR_HOST}:{OUR_PORT}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
