import pathlib
import struct


class Llama2Tokenizer:
    """Exact pure-Python implementation of karpathy/llama2.c tokenizer.bin."""

    def __init__(self, tokenizer_path: str | pathlib.Path, vocab_size: int = 32000) -> None:
        self.vocab_size = vocab_size
        self.vocab: list[str] = []
        self.scores: list[float] = []
        self.token_to_id: dict[str, int] = {}

        with open(tokenizer_path, "rb") as f:
            self.max_token_length = struct.unpack("<i", f.read(4))[0]
            for idx in range(vocab_size):
                score = struct.unpack("<f", f.read(4))[0]
                str_len = struct.unpack("<i", f.read(4))[0]
                piece = f.read(str_len).decode("utf-8", errors="replace")
                self.scores.append(score)
                self.vocab.append(piece)
                self.token_to_id[piece] = idx

        self.bos_id = 1
        self.eos_id = 2

    def decode_token(self, prev_token: int, token: int) -> str:
        piece = self.vocab[token]
        if prev_token == self.bos_id and piece.startswith(" "):
            piece = piece[1:]
        if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
            try:
                return bytes([int(piece[3:5], 16)]).decode("utf-8", errors="replace")
            except ValueError:
                pass
        return piece

    def decode(self, tokens: list[int]) -> str:
        out: list[str] = []
        prev = self.bos_id
        for tok in tokens:
            if tok in (self.bos_id, self.eos_id):
                prev = tok
                continue
            out.append(self.decode_token(prev, tok))
            prev = tok
        return "".join(out)

    def encode(self, text: str, bos: bool = True, eos: bool = False) -> list[int]:
        tokens: list[int] = []
        if bos:
            tokens.append(self.bos_id)
        if text:
            dummy_prefix = self.token_to_id.get(" ")
            if dummy_prefix is not None:
                tokens.append(dummy_prefix)

        for ch in text:
            tid = self.token_to_id.get(ch)
            if tid is not None:
                tokens.append(tid)
            else:
                for b in ch.encode("utf-8"):
                    tokens.append(b + 3)

        while len(tokens) >= 2:
            best_score = -1e10
            best_id = -1
            best_idx = -1
            for i in range(len(tokens) - 1):
                merged = self.vocab[tokens[i]] + self.vocab[tokens[i + 1]]
                tid = self.token_to_id.get(merged)
                if tid is not None and self.scores[tid] > best_score:
                    best_score = self.scores[tid]
                    best_id = tid
                    best_idx = i
            if best_idx == -1:
                break
            tokens[best_idx] = best_id
            tokens.pop(best_idx + 1)

        if eos:
            tokens.append(self.eos_id)
        return tokens
