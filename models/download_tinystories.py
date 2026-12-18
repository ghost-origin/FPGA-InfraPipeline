import pathlib
import struct
import sys

import requests


ROOT = pathlib.Path(__file__).resolve().parent
TARGET_DIR = ROOT / "tinystories15m"

EXPECTED_SIZES = {
    "stories15M.bin": 60816028,
    "tokenizer.bin": 433869,
}

FILES = {
    "stories15M.bin": [
        "https://hf-mirror.com/karpathy/tinyllamas/resolve/main/stories15M.bin",
        "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin",
    ],
    "tokenizer.bin": [
        "https://ghfast.top/https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin",
        "https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin",
    ],
}


def download_file(name: str, urls: list[str], dest: pathlib.Path) -> None:
    expected = EXPECTED_SIZES.get(name, 0)
    if dest.exists() and (expected == 0 or dest.stat().st_size == expected):
        print(f"[SKIP] {name} verified ({dest.stat().st_size} bytes)", flush=True)
        return
    if dest.exists():
        print(f"[CLEAN] Removing incomplete {name} ({dest.stat().st_size} != {expected})", flush=True)
        dest.unlink()

    last_err = None
    for url in urls:
        try:
            print(f"[GET] {name} <- {url}", flush=True)
            with requests.get(url, stream=True, timeout=(15, 30)) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length", 0))
                got = 0
                next_report = 10 * 1024 * 1024
                tmp = dest.with_suffix(dest.suffix + ".part")
                with open(tmp, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 512):
                        if not chunk:
                            continue
                        f.write(chunk)
                        got += len(chunk)
                        if got >= next_report:
                            pct = f" ({got * 100.0 / total:.1f}%)" if total else ""
                            print(f"  {name}: {got / (1024*1024):.1f} MB{pct}", flush=True)
                            next_report += 10 * 1024 * 1024
                if total and got != total:
                    raise IOError(f"Truncated download: got {got}, expected {total}")
                if expected and got != expected:
                    raise IOError(f"Unexpected size: got {got}, expected {expected}")
                tmp.replace(dest)
            print(f"[OK] {name}: {got} bytes (verified)", flush=True)
            return
        except Exception as exc:
            last_err = exc
            print(f"[WARN] Failed from {url}: {exc}", flush=True)
    raise RuntimeError(f"Failed to download {name}: {last_err}")


def inspect_model(model_path: pathlib.Path) -> None:
    with open(model_path, "rb") as f:
        header = f.read(28)
    dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = struct.unpack("7i", header)
    shared = vocab_size > 0
    vocab_size = abs(vocab_size)
    print(
        f"[MODEL HEADER] dim={dim}, hidden_dim={hidden_dim}, n_layers={n_layers}, "
        f"n_heads={n_heads}, n_kv_heads={n_kv_heads}, vocab_size={vocab_size}, "
        f"seq_len={seq_len}, shared_weights={shared}",
        flush=True,
    )


def main() -> None:
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    for name, urls in FILES.items():
        download_file(name, urls, TARGET_DIR / name)
    inspect_model(TARGET_DIR / "stories15M.bin")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("ERROR:", e, file=sys.stderr)
        sys.exit(1)
