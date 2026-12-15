"""Read a GGUF header: settings, and every tensor's name, type and size. Works on a local file or on a URL, where only
the first few megabytes are fetched with range requests, so a 20 GB model can be judged without downloading it."""
from __future__ import annotations

import re
import struct
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

# ggml type id -> (name, values per block, bytes per block)
TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17),
}
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class _Local:
    def __init__(self, path: Path):
        self.f, self.size = open(path, "rb"), Path(path).stat().st_size

    def read(self, pos: int, n: int) -> bytes:
        self.f.seek(pos)
        return self.f.read(n)

    def close(self):
        self.f.close()


class _Remote:
    """Fetches 2 MB pieces on demand. Hugging Face serves ranges on its resolve URLs."""
    STEP = 2 << 20

    def __init__(self, url: str, size: int | None = None):
        self.url, self.size, self.buf, self.start = url, size, b"", 0

    def read(self, pos: int, n: int) -> bytes:
        while pos + n > self.start + len(self.buf):
            a = self.start + len(self.buf)
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{a + max(self.STEP, n) - 1}", "User-Agent": "nsengine"})
            with urllib.request.urlopen(req, timeout=60) as r:
                chunk = r.read()
                if self.size is None and (cr := r.headers.get("Content-Range")):
                    self.size = int(cr.rsplit("/", 1)[1])
            if not chunk:
                raise EOFError(self.url)
            self.buf += chunk
        return self.buf[pos - self.start: pos - self.start + n]

    def close(self):
        pass


@dataclass
class Tensor:
    name: str
    shape: tuple
    type: int
    offset: int
    nbytes: int = 0

    @property
    def type_name(self) -> str:
        return TYPES.get(self.type, (f"type{self.type}",))[0]

    @property
    def block(self) -> int | None:
        m = re.match(r"blk\.(\d+)\.", self.name)
        return int(m.group(1)) if m else None

    @property
    def role(self) -> str:
        """The tensor's job, without its block number and the .weight suffix: attn_q, ffn_down, token_embd ..."""
        return re.sub(r"\.(weight|bias)$", "", re.sub(r"^blk\.\d+\.", "", self.name))


@dataclass
class Header:
    meta: dict
    tensors: list[Tensor] = field(default_factory=list)
    file_size: int | None = None

    @property
    def arch(self) -> str:
        return self.meta.get("general.architecture", "?")

    def get(self, key: str, default=None):
        return self.meta.get(f"{self.arch}.{key}", default)

    @property
    def blocks(self) -> int:
        return int(self.get("block_count", 0))

    def per_layer(self, key: str, default=0) -> list:
        v = self.get(key, default)
        return list(v) if isinstance(v, list) else [v] * self.blocks

    def kv_bytes_per_token(self, cache_bytes: float = 2.0) -> float:
        """Memory the attention cache needs per token of context. Layers without full attention (linear attention, state space,
        convolution) keep a fixed-size state instead, so they add nothing per token. Sliding-window layers are counted fully,
        which overestimates a little."""
        heads = self.per_layer("attention.head_count", 0)
        kv = self.per_layer("attention.head_count_kv", 0)
        n_embd = int(self.get("embedding_length", 0))
        k_len = self.get("attention.key_length") or (n_embd // max(1, max(heads) if heads else 1))
        v_len = self.get("attention.value_length") or k_len
        full = self.full_attention_layers()
        total = 0
        for i in range(self.blocks):
            if full is not None and i not in full:
                continue
            h = kv[i] if i < len(kv) else 0
            if h == 0 and full is None and i < len(heads):
                h = heads[i]
            total += h * (k_len + v_len)
        return total * cache_bytes

    def full_attention_layers(self) -> set[int] | None:
        """Which blocks keep a growing attention cache, or None if every block with attention heads does."""
        every = self.get("full_attention_interval")
        if every:
            return {i for i in range(self.blocks) if (i + 1) % int(every) == 0}
        if self.tensors:
            have = {t.block for t in self.tensors if t.block is not None and t.role in ("attn_k", "attn_q", "attn_v")}
            if have and len(have) < self.blocks:
                return have
        kv = self.get("attention.head_count_kv")
        if isinstance(kv, list):
            return {i for i, h in enumerate(kv) if h}
        return None

    def params(self) -> int:
        n = 0
        for t in self.tensors:
            p = 1
            for d in t.shape:
                p *= d
            n += p
        return n

    def weights_bytes(self) -> int:
        return sum(t.nbytes for t in self.tensors)

    def type_mix(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in self.tensors:
            out[t.type_name] = out.get(t.type_name, 0) + t.nbytes
        return dict(sorted(out.items(), key=lambda x: -x[1]))


def read(src: str | Path, size: int | None = None, tensors: bool = True) -> Header:
    """Parse the header of a local file or an http(s) URL."""
    src_s = str(src)
    io = _Remote(src_s, size) if src_s.startswith(("http://", "https://")) else _Local(Path(src))
    pos = 0

    def take(n: int) -> bytes:
        nonlocal pos
        b = io.read(pos, n)
        if len(b) < n:
            raise EOFError("GGUF header is cut short")
        pos += n
        return b

    def num(fmt: str):
        return struct.unpack(fmt, take(struct.calcsize(fmt)))[0]

    def string() -> str:
        return take(num("<Q")).decode("utf8", "replace")

    def value(t: int):
        if t == 8:
            return string()
        if t == 9:
            sub, n = num("<I"), num("<Q")
            if sub in _SCALAR and n > 4096:  # long arrays of numbers (token scores, types): skip, keep the length
                take(n * struct.calcsize(_SCALAR[sub]))
                return n
            if sub == 8 and n > 4096:  # the vocabulary: skip it
                for _ in range(n):
                    take(num("<Q"))
                return n
            return [value(sub) for _ in range(n)]
        return num(_SCALAR[t])

    try:
        if take(4) != b"GGUF":
            raise ValueError(f"not a GGUF file: {src_s}")
        version = num("<I")
        n_t, n_kv = num("<Q"), num("<Q")
        meta = {"gguf.version": version}
        for _ in range(n_kv):
            k = string()
            meta[k] = value(num("<I"))
        h = Header(meta, [], io.size)
        if not tensors:
            return h
        for _ in range(n_t):
            name = string()
            dims = tuple(num("<Q") for _ in range(num("<I")))
            h.tensors.append(Tensor(name, dims, num("<I"), num("<Q")))
        align = int(meta.get("general.alignment", 32))
        data = pos + (-pos % align)
        ordered = sorted(h.tensors, key=lambda t: t.offset)
        for a, b in zip(ordered, ordered[1:] + [None]):
            if b is not None:
                a.nbytes = b.offset - a.offset
            elif io.size:
                a.nbytes = io.size - data - a.offset
            else:
                a.nbytes = _type_bytes(a)
        for t in h.tensors:  # padding can make offsets a little larger than the data; prefer the exact size when known
            exact = _type_bytes(t)
            if exact and abs(exact - t.nbytes) < align * 2:
                t.nbytes = exact
        return h
    finally:
        io.close()


def _type_bytes(t: Tensor) -> int:
    if t.type not in TYPES:
        return 0
    _, per, size = TYPES[t.type]
    n = 1
    for d in t.shape:
        n *= d
    return n // per * size


# ---- tensor groups for layer-wise quantization

def depth(block: int, blocks: int, parts: int = 3) -> str:
    return ("early", "middle", "late")[min(parts - 1, block * parts // max(1, blocks))] if parts == 3 else str(block * parts // blocks)


# Roles that are changed together: the gate and up projections feed the same product, and the four full-attention
# projections are small one by one.
MERGE = [(re.compile(r"^ffn_(up|gate)(_exps|_shexp)?$"), r"ffn_up+gate\2"), (re.compile(r"^attn_(q|k|v|output)$"), "attn_q/k/v/output")]


def merged_role(role: str) -> str:
    for rx, to in MERGE:
        if rx.match(role):
            return rx.sub(to, role)
    return role


def _role_rx(roles: set[str]) -> str:
    return re.escape(next(iter(roles))) if len(roles) == 1 else "(" + "|".join(sorted(map(re.escape, roles))) + ")"


def groups(h: Header, split_share: float = 0.12, min_share: float = 0.004) -> dict[str, dict]:
    """Tensor groups whose bit width can be changed together. A role (ffn_down, attn_qkv, ...) is one group; roles holding more than
    split_share of the weights are split into early, middle and late blocks, since depth matters most for them. Tiny roles (norms,
    biases) are left out: they stay at full precision anyway. Each group comes with a pattern for llama-quantize --tensor-type,
    anchored on both sides, so attn_q never catches attn_qkv."""
    quantizable = [t for t in h.tensors if len(t.shape) >= 2 and t.shape[0] % 32 == 0 and t.name.endswith(".weight")]
    total = sum(t.nbytes for t in quantizable) or 1
    roles: dict[str, list[Tensor]] = {}
    for t in quantizable:
        roles.setdefault(merged_role(t.role), []).append(t)
    out = {}
    for role, ts in roles.items():
        size = sum(t.nbytes for t in ts)
        if size / total < min_share:
            continue
        rx = _role_rx({t.role for t in ts})
        blocks = sorted({t.block for t in ts if t.block is not None})
        if size / total > split_share and len(blocks) >= 6:
            for part in ("early", "middle", "late"):
                bs = [b for b in blocks if depth(b, h.blocks) == part]
                sel = [t for t in ts if t.block in bs]
                if sel:
                    out[f"{role} {part}"] = {"pattern": rf"blk\.({'|'.join(map(str, bs))})\.{rx}\.weight", "mb": _mb(sel), "tensors": len(sel), "role": role}
        else:
            pat = rf"blk\.\d+\.{rx}\.weight" if blocks else rf"^{rx}\.weight"
            out[role] = {"pattern": pat, "mb": _mb(ts), "tensors": len(ts), "role": role}
    return dict(sorted(out.items(), key=lambda x: -x[1]["mb"]))


def _mb(ts: list[Tensor]) -> float:
    return round(sum(t.nbytes for t in ts) / 1e6, 1)


def describe(h: Header) -> dict:
    full = h.full_attention_layers()
    return {"arch": h.arch, "name": h.meta.get("general.name"), "blocks": h.blocks, "params_b": round(h.params() / 1e9, 2) if h.tensors else None,
            "gb": round((h.file_size or h.weights_bytes()) / 1e9, 3), "ctx_trained": h.get("context_length"),
            "full_attention_blocks": len(full) if full is not None else h.blocks, "kv_kb_per_token": round(h.kv_bytes_per_token() / 1024, 1),
            "experts": h.get("expert_count"), "experts_used": h.get("expert_used_count"),
            "types": {k: round(v / 1e6) for k, v in h.type_mix().items()} if h.tensors else None}
