import re
import struct

from nsengine import gguf


def _s(x: str) -> bytes:
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, meta: dict, tensors: list[tuple[str, tuple, int]]):
    """A tiny but valid GGUF: metadata, tensor infos, then zeroed data at the right offsets."""
    kv = b""
    for k, v in meta.items():
        kv += _s(k)
        if isinstance(v, str):
            kv += struct.pack("<I", 8) + _s(v)
        elif isinstance(v, list):
            kv += struct.pack("<I", 9) + struct.pack("<IQ", 4, len(v)) + b"".join(struct.pack("<I", x) for x in v)
        else:
            kv += struct.pack("<I", 4) + struct.pack("<I", v)
    infos, off = b"", 0
    sizes = []
    for name, shape, t in tensors:
        infos += _s(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in shape) + struct.pack("<IQ", t, off)
        n = 1
        for d in shape:
            n *= d
        _, per, size = gguf.TYPES[t]
        nbytes = n // per * size
        sizes.append(nbytes)
        off += nbytes + (-nbytes % 32)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)) + kv + infos
    head += b"\0" * (-len(head) % 32)
    with open(path, "wb") as f:
        f.write(head)
        for s in sizes:
            f.write(b"\0" * (s + (-s % 32)))
    return sizes


def hybrid(tmp_path, blocks=12):
    """A small model shaped like Qwen3.5: linear attention in most blocks, full attention every 4th."""
    t = [("token_embd.weight", (256, 1000), 14)]
    for b in range(blocks):
        if (b + 1) % 4 == 0:
            t += [(f"blk.{b}.attn_q.weight", (256, 512), 12), (f"blk.{b}.attn_k.weight", (256, 64), 12),
                  (f"blk.{b}.attn_v.weight", (256, 64), 12), (f"blk.{b}.attn_output.weight", (256, 256), 12)]
        else:
            t += [(f"blk.{b}.attn_qkv.weight", (256, 768), 12), (f"blk.{b}.ssm_out.weight", (256, 256), 12)]
        t += [(f"blk.{b}.ffn_up.weight", (256, 1024), 12), (f"blk.{b}.ffn_gate.weight", (256, 1024), 12),
              (f"blk.{b}.ffn_down.weight", (1024, 256), 14), (f"blk.{b}.attn_norm.weight", (256,), 0)]
    meta = {"general.architecture": "qwen35", "qwen35.block_count": blocks, "qwen35.embedding_length": 256,
            "qwen35.attention.head_count": 8, "qwen35.attention.head_count_kv": 2, "qwen35.attention.key_length": 32,
            "qwen35.attention.value_length": 32, "qwen35.full_attention_interval": 4, "general.name": "tiny"}
    p = tmp_path / "tiny.gguf"
    sizes = write_gguf(p, meta, t)
    return p, t, sizes


def test_reads_settings_tensors_and_exact_sizes(tmp_path):
    p, t, sizes = hybrid(tmp_path)
    h = gguf.read(p)
    assert h.arch == "qwen35" and h.blocks == 12 and len(h.tensors) == len(t)
    assert [x.nbytes for x in h.tensors] == sizes
    assert h.tensors[0].type_name == "Q6_K" and h.tensors[1].role in ("attn_qkv",)


def test_attention_cache_counts_only_full_attention_blocks(tmp_path):
    h = gguf.read(hybrid(tmp_path)[0])
    assert h.full_attention_layers() == {3, 7, 11}
    assert h.kv_bytes_per_token() == 3 * 2 * (32 + 32) * 2


def test_groups_cover_each_tensor_once_and_never_overlap(tmp_path):
    h = gguf.read(hybrid(tmp_path)[0])
    gs = gguf.groups(h, split_share=0.2)
    names = [x.name for x in h.tensors]
    seen = {}
    for g, info in gs.items():
        hit = [n for n in names if re.search(info["pattern"], n)]
        assert len(hit) == info["tensors"], g
        for n in hit:
            assert n not in seen, (n, g, seen.get(n))
            seen[n] = g
    assert "attn_q/k/v/output" in gs  # the four small projections move together
    assert not any(re.search(gs["attn_q/k/v/output"]["pattern"], n) for n in names if "attn_qkv" in n)
    assert {"ffn_up+gate early", "ffn_up+gate middle", "ffn_up+gate late"} <= set(gs)  # big roles are split by depth
    assert not any("norm" in n for n in seen)  # norms stay at full precision


def test_header_only(tmp_path):
    h = gguf.read(hybrid(tmp_path)[0], tensors=False)
    assert h.tensors == [] and h.get("full_attention_interval") == 4
