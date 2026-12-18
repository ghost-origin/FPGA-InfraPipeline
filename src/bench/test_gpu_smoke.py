import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.gateway.gpu_engine import GPULlama2Engine
from src.gateway.tokenizer import Llama2Tokenizer


def main() -> None:
    model_dir = ROOT / "models" / "tinystories15m"
    tok = Llama2Tokenizer(model_dir / "tokenizer.bin")
    eng = GPULlama2Engine(model_dir / "stories15M.bin")
    prompt = "Once upon a time, there was a little robot who lived on a green board."
    ids = tok.encode(prompt)
    # Warmup GPU
    eng.generate_full(ids, max_new_tokens=8)
    # Measured run
    res = eng.generate_full(ids, max_new_tokens=80)
    print(f"[GPU RTX 4060] device={eng.device}, prompt_tokens={len(ids)}")
    print(
        f"[GPU RTX 4060] prefill={res['prefill_ms']:.2f} ms, "
        f"decode={res['decode_ms']:.2f} ms, decode_tps={res['decode_tps']:.1f} tok/s"
    )
    print("[GPU OUTPUT]", tok.decode(ids + res["tokens"]))


if __name__ == "__main__":
    main()
