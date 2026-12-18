import json
import os
import pathlib
import sys
import threading
import time
from typing import Iterator

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.gateway.gpu_engine import GPULlama2Engine
from src.gateway.pynq_client import PynqDecodeClient
from src.gateway.tokenizer import Llama2Tokenizer

MODEL_DIR = ROOT / "models" / "tinystories15m"
UI_FILE = ROOT / "src" / "ui" / "index.html"

app = FastAPI(title="RTX 4060 + PYNQ-Z2 Heterogeneous LLM Gateway")

tokenizer = Llama2Tokenizer(MODEL_DIR / "tokenizer.bin")
gpu_engine = GPULlama2Engine(MODEL_DIR / "stories15M.bin", device=os.environ.get("HOST_DEVICE", "cuda"))
pynq_client = PynqDecodeClient("192.168.2.99", 5000)
gpu_lock = threading.Lock()


class GenerateReq(BaseModel):
    prompt: str = "Once upon a time, there was a little robot who lived on a green board."
    max_new_tokens: int = 80
    mode: str = "hetero_co_decode"  # hetero_co_decode | hetero_pd | gpu_only | pynq_standalone
    use_int8: bool = True
    use_fpga: bool = False
    kv_fp16: bool = True


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return UI_FILE.read_text(encoding="utf-8")


@app.get("/api/status")
def status() -> dict:
    board_ok = False
    board_backend = "OFFLINE"
    try:
        s = pynq_client.ping()
        board_ok = True
        board_backend = s.backend_name
    except Exception:
        pass
    bench_p3 = ROOT / "docs" / "bench_phase3_critical_path_v2.json"
    bench_p2 = ROOT / "docs" / "bench_phase2_fpga_accel.json"
    bench_p1 = ROOT / "docs" / "bench_phase1_tinystories15m.json"
    bench_path = bench_p3 if bench_p3.exists() else (bench_p2 if bench_p2.exists() else bench_p1)
    bench = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.exists() else None
    return {
        "gpu": str(gpu_engine.device),
        "model": "TinyStories-15M",
        "pynq1_online": board_ok,
        "pynq1_backend": board_backend,
        "latest_bench": bench,
    }


@app.post("/api/generate")
def generate(req: GenerateReq):
    ids = tokenizer.encode(req.prompt)
    max_new = max(1, min(req.max_new_tokens, gpu_engine.cfg.seq_len - len(ids) - 1))

    def event_stream() -> Iterator[str]:
        def emit(obj: dict) -> str:
            return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

        if req.mode == "gpu_only":
            with gpu_lock:
                res = gpu_engine.generate_full(ids, max_new_tokens=max_new)
            prev = ids[-1]
            for tok in res["tokens"]:
                if tok == 2:
                    break
                piece = tokenizer.decode_token(prev, tok)
                prev = tok
                yield emit({"type": "token", "text": piece})
            yield emit({
                "type": "done",
                "mode": "RTX 4060 GPU Only",
                "ttft_ms": round(res["prefill_ms"], 2),
                "kv_ms": 0.0,
                "decode_tps": round(res["decode_tps"], 2),
                "tokens": len(res["tokens"]),
            })
            return

        if req.mode == "pynq_standalone":
            prev = ids[-1]
            n_toks = 0
            for ev in pynq_client.stream_standalone(
                ids, max_new_tokens=max_new, use_int8=req.use_int8, use_fpga=req.use_fpga
            ):
                if ev[0] == "token":
                    tok = ev[1]
                    if tok != 2:
                        yield emit({"type": "token", "text": tokenizer.decode_token(prev, tok)})
                        prev = tok
                        n_toks += 1
                else:
                    summary = ev[2]
                    yield emit({
                        "type": "done",
                        "mode": f"PYNQ-Z2 Standalone ({summary.backend_name})",
                        "ttft_ms": round(summary.prefill_us / 1000.0, 2),
                        "kv_ms": 0.0,
                        "decode_tps": round(summary.decode_tps, 2),
                        "tokens": n_toks,
                    })
            return

        if req.mode == "hetero_stream_pd":
            with gpu_lock:
                pf_gen = gpu_engine.prefill_streaming(ids, kv_fp16=req.kv_fp16)
                prev = ids[-1]
                n_toks = 0
                ttft_ms = 0.0
                for ev in pynq_client.stream_pipelined_pd(
                    ids, pf_gen, gpu_engine.cfg.dim,
                    max_new_tokens=max_new, kv_fp16=req.kv_fp16,
                    use_int8=req.use_int8, use_fpga=req.use_fpga,
                    co_decode=True, lm_head_fn=gpu_engine.lm_head_argmax,
                ):
                    if ev[0] == "first":
                        tok, ttft_ms = ev[1], ev[2]
                        yield emit({"type": "token", "text": tokenizer.decode_token(prev, tok)})
                        prev = tok
                        n_toks = 1
                    elif ev[0] == "token":
                        tok = ev[1]
                        if tok != 2:
                            yield emit({"type": "token", "text": tokenizer.decode_token(prev, tok)})
                            prev = tok
                            n_toks += 1
                    else:
                        summary = ev[2]
                        yield emit({
                            "type": "done",
                            "mode": f"Layer-Streaming Pipelined Co-Decode ({summary.backend_name})",
                            "ttft_ms": round(ttft_ms, 2),
                            "kv_ms": round(summary.kv_recv_us / 1000.0, 2),
                            "decode_tps": round(summary.decode_tps, 2),
                            "tokens": n_toks,
                        })
            return

        if req.mode == "hetero_co_decode":
            with gpu_lock:
                pf = gpu_engine.prefill(ids, kv_fp16=req.kv_fp16)

            prev = ids[-1]
            yield emit({"type": "token", "text": tokenizer.decode_token(prev, pf.first_token)})
            prev = pf.first_token
            n_toks = 1

            def run_lm_head(h_np):
                with gpu_lock:
                    return gpu_engine.lm_head_argmax(h_np)

            for ev in pynq_client.stream_co_decode_with_kv(
                pf.prompt_len,
                pf.first_token,
                pf.kv_cache,
                gpu_engine.cfg.dim,
                run_lm_head,
                max_new_tokens=max_new,
                use_int8=req.use_int8,
                use_fpga=req.use_fpga,
            ):
                if ev[0] == "token":
                    tok = ev[1]
                    if tok != 2:
                        yield emit({"type": "token", "text": tokenizer.decode_token(prev, tok)})
                        prev = tok
                        n_toks += 1
                else:
                    kv_send_ms, summary = ev[1], ev[2]
                    yield emit({
                        "type": "done",
                        "mode": f"Split Co-Decode: PYNQ 6 Layers ({summary.backend_name}) + RTX 4060 LM Head",
                        "ttft_ms": round(pf.prefill_ms + pf.kv_pack_ms + kv_send_ms, 2),
                        "gpu_prefill_ms": round(pf.prefill_ms, 2),
                        "kv_ms": round(summary.kv_recv_us / 1000.0, 2),
                        "kv_kb": round(pf.kv_cache.nbytes / 1024.0, 1),
                        "decode_tps": round(summary.decode_tps, 2),
                        "tokens": n_toks,
                    })
            return

        # Default: hetero_pd (RTX 4060 Prefill -> Gigabit Ethernet KV -> PYNQ-Z2 Decode)
        with gpu_lock:
            pf = gpu_engine.prefill(ids, kv_fp16=req.kv_fp16)

        prev = ids[-1]
        first_piece = tokenizer.decode_token(prev, pf.first_token)
        prev = pf.first_token
        yield emit({"type": "token", "text": first_piece})

        n_toks = 1
        for ev in pynq_client.stream_decode_with_kv(
            pf.prompt_len,
            pf.first_token,
            pf.kv_cache,
            max_new_tokens=max_new,
            use_int8=req.use_int8,
            use_fpga=req.use_fpga,
        ):
            if ev[0] == "token":
                tok = ev[1]
                if tok != 2:
                    yield emit({"type": "token", "text": tokenizer.decode_token(prev, tok)})
                    prev = tok
                    n_toks += 1
            else:
                kv_send_ms, summary = ev[1], ev[2]
                yield emit({
                    "type": "done",
                    "mode": f"RTX 4060 Prefill + PYNQ-Z2 Decode ({summary.backend_name})",
                    "ttft_ms": round(pf.prefill_ms + pf.kv_pack_ms + kv_send_ms, 2),
                    "gpu_prefill_ms": round(pf.prefill_ms, 2),
                    "kv_ms": round(summary.kv_recv_us / 1000.0, 2),
                    "kv_kb": round(pf.kv_cache.nbytes / 1024.0, 1),
                    "decode_tps": round(summary.decode_tps, 2),
                    "tokens": n_toks,
                })

    return StreamingResponse(event_stream(), media_type="text/event-stream")
