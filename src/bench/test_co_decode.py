import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.gateway.gpu_engine import GPULlama2Engine
from src.gateway.pynq_client import PynqDecodeClient
from src.gateway.tokenizer import Llama2Tokenizer


def main() -> None:
    model_dir = ROOT / "models" / "tinystories15m"
    tok = Llama2Tokenizer(model_dir / "tokenizer.bin")
    eng = GPULlama2Engine(model_dir / "stories15M.bin")
    client = PynqDecodeClient("192.168.2.99", 5000)

    prompt = "Once upon a time, there was a little robot who lived on a green board."
    ids = tok.encode(prompt)
    max_new = 64

    # Warmup
    eng.prefill(ids, kv_fp16=True)

    gpu_ref = eng.generate_full(ids, max_new_tokens=max_new)
    pf = eng.prefill(ids, kv_fp16=True)

    pd_full = client.decode_with_kv(
        pf.prompt_len, pf.first_token, pf.kv_cache, max_new_tokens=max_new, use_int8=True
    )

    co_tokens = [pf.first_token]
    co_summary = None
    co_kv_send_ms = 0.0
    for ev in client.stream_co_decode_with_kv(
        pf.prompt_len, pf.first_token, pf.kv_cache, eng.cfg.dim,
        eng.lm_head_argmax, max_new_tokens=max_new, use_int8=True
    ):
        if ev[0] == "token":
            co_tokens.append(ev[1])
        else:
            co_kv_send_ms, co_summary = ev[1], ev[2]

    n_cmp = min(len(gpu_ref["tokens"]), len(co_tokens))
    matches = sum(a == b for a, b in zip(gpu_ref["tokens"][:n_cmp], co_tokens[:n_cmp]))

    print(f"[GPU Full]            {gpu_ref['decode_tps']:.2f} tok/s (prefill {gpu_ref['prefill_ms']:.2f} ms)")
    print(f"[PYNQ Full Decode]    {pd_full.summary.decode_tps:.2f} tok/s (all 6 layers + 32K lm_head on PYNQ)")
    print(
        f"[Split Co-Decode]     {co_summary.decode_tps:.2f} tok/s "
        f"(6 layers on PYNQ + 32K lm_head on RTX 4060, speedup={co_summary.decode_tps / pd_full.summary.decode_tps:.2f}x!)"
    )
    print(f"[Alignment vs GPU]    {matches}/{n_cmp} exact tokens matched")
    print(f"[CO-DECODE TEXT]      {tok.decode(ids + co_tokens[:45])}")


if __name__ == "__main__":
    main()
