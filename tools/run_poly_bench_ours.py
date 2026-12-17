#!/usr/bin/env python3
"""Drive PolyStrata's own `polystrata.py benchmark` against our qwen4_fast_iq engine
and the same abliterated IQ2_S model used for the PolyStrata-side run."""
import os
import pathlib
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path(r"C:\Users\Jacob\Projects\qwen4-3070")
BENCH = pathlib.Path(r"C:\Users\Jacob\.polystrata_bench")
POLY_ROOT = pathlib.Path(os.environ.get("TEMP", r"C:\Users\Jacob\AppData\Local\Temp")) / "PolyStrata"
LOG = BENCH / "our_bench_server.err.log"
OUT_JSON = BENCH / "ours_own_bench.json"
OUT_TXT = BENCH / "ours_own_bench.out.txt"


def wait_http(url, timeout=180.0, cond=None):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                data = r.read().decode("utf-8", "replace")
                if cond is None or cond(data):
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def kill_tree(pid):
    try:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, timeout=15)
    except Exception:
        pass


def main():
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["QWEN4_CPU_SHARE"] = "0"
    env["QWEN4_SCHED_SPIN"] = "1"
    env["QWEN4_CPU_THREADS"] = "8"
    env["QWEN4_MAIN_CPU"] = "15"
    env["QWEN4_MAIN_PRIO"] = "2"
    env["QWEN4_KV_POOL_SETS"] = "2048"
    env["QWEN4_GPU_COLD_PCT"] = "50"
    env["QWEN4_ADAPT_EARLY_SWAPS"] = "192"
    env["QWEN4_ADAPT_EARLY_PERIOD"] = "1"
    env["QWEN4_ADAPT_SWAPS"] = "64"
    env["QWEN4_ADAPT_LATE_PERIOD"] = "1"
    env["SHIM_ENGINE_LOG"] = str(LOG)
    env["PYTHONPATH"] = str(BENCH / "pydeps") + os.pathsep + env.get("PYTHONPATH", "")

    model = r"C:\Users\Jacob\.qwen4_fast\models\iq2s_abl\qwen4_iq.q4iq"
    ple = r"C:\Users\Jacob\Documents\Strata\Models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
    dflash = r"C:\Users\Jacob\.qwen4_fast\models\iq3_xxs\dflash2_q4.q4iq"
    tok = str(BENCH / "tok_ours")
    engine = str(ROOT / "build-win" / "qwen4_fast_iq.exe")
    engine_cmd = " ".join([
        f'"{engine}"', "--model", f'"{model}"', "--ple-gguf", f'"{ple}"',
        "--dflash", f'"{dflash}"', "--max-seq", "262144", "--kv", "int4", "--mode", "hybrid",
        "--pf-chunk", "4096", "--vram-reserve-mb", "768", "--tree-stop-p", "0",
        "--ple-io", "direct", "--prefix-cache-slots", "8", "--serve-stdin",
    ])
    serve_cmd = [
        sys.executable, str(ROOT / "tools" / "serve.py"),
        "--host", "127.0.0.1", "--port", "8081",
        "--tokenizer", tok, "--models-dir", str(pathlib.Path.home() / ".qwen4_fast" / "models"),
        "--thinking-answer-reserve", "0", "--thinking-budget", "0",
        "--engine-cmd", engine_cmd,
    ]
    logf = open(LOG, "w", encoding="utf-8", errors="replace")
    print("[ours-bench] starting our serve.py on 8081 ...", flush=True)
    srv = subprocess.Popen(serve_cmd, cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL,
                           stdout=logf, stderr=subprocess.STDOUT)
    shim = None
    try:
        if not wait_http("http://127.0.0.1:8081/health", timeout=150.0,
                         cond=lambda s: '"status"' in s or '"ok"' in s):
            raise RuntimeError("our server did not become ready")
        print("[ours-bench] our server ready; starting shim on 8080 ...", flush=True)
        shim = subprocess.Popen([sys.executable, str(ROOT / "build-win" / "poly_bench_shim.py"), "8080"],
                                env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if not wait_http("http://127.0.0.1:8080/health", timeout=20.0, cond=lambda s: '"strata"' in s):
            raise RuntimeError("shim did not become ready")
        print("[ours-bench] running PolyStrata's polystrata.py benchmark ...", flush=True)
        bcmd = [sys.executable, str(POLY_ROOT / "terminal" / "polystrata.py"), "benchmark",
                "--model", "qwen4-iq2s-abl-ours", "--max-tokens", "256", "--json", str(OUT_JSON)]
        p = subprocess.run(bcmd, cwd=str(POLY_ROOT), env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                           timeout=300)
        OUT_TXT.write_text(p.stdout, encoding="utf-8", errors="replace")
        print(p.stdout, flush=True)
        print(f"[ours-bench] rc={p.returncode}", flush=True)
    finally:
        if shim is not None and shim.poll() is None:
            kill_tree(shim.pid)
        if srv.poll() is None:
            kill_tree(srv.pid)
        logf.close()


if __name__ == "__main__":
    main()
