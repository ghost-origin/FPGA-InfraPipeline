import pathlib
import struct
import sys
import urllib.request


ROOT = pathlib.Path(__file__).resolve().parent
TARGET_DIR = ROOT / "tinystories15m"

FILES = {
    "stories15M.bin": [
        "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin",
        "https://hf-mirror.com/karpathy/tinyllamas/resolve/main/stories15M.bin",
    ],
    "tokenizer.bin": [
        "https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin",
        "https://ghfast.top/https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin",
    ],
}


def download_file(name: str, urls: list[str], dest: pathlib.Path) -> None:
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"[SKIP] {name} already exists ({dest.stat().st_size} bytes)")
        return
    last_err = None
    for url in urls:
        try:
            print(f"[GET] {name} <- {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as f:
                total = 0
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    f.write(chunk)
                    total += len(chunk)
            print(f"[OK] {name}: {total} bytes")
            return
        except Exception as exc:
            last_err = exc
            print(f"[WARN] Failed from {url}: {exc}")
            if dest.exists():
                dest.unlink()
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
        f"seq_len={seq_len}, shared_weights={shared}"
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
