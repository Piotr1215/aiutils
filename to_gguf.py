"""Write a fine-tuned Qwen3 as a GGUF file that Ollama can import.

Everything but the weights (tokenizer, architecture) is copied from the GGUF of
the untuned model, which Ollama already has, so no converter is needed."""
import os
import pathlib
import re
import struct

import torch
from safetensors import safe_open

UINT32, FLOAT32, STRING, ARRAY = 4, 6, 8, 9
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
F32, F16 = 0, 1   # the same numbers name a tensor's type and general.file_type
TYPES = {F32: torch.float32, F16: torch.float16}
ALIGN = 32
NAMES = {"model.embed_tokens": "token_embd", "model.norm": "output_norm", "lm_head": "output",
         "input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm",
         "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output",
         "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm",
         "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down"}


def gguf_name(name):
    """model.layers.3.mlp.up_proj.weight is blk.3.ffn_up.weight."""
    layer, part, kind = re.fullmatch(r"(?:model\.layers\.(\d+)\.)?(.+)\.(weight|bias)", name).groups()
    if part not in NAMES:
        raise RuntimeError(f"no GGUF name for {name}")
    return f"{f'blk.{layer}.' if layer else ''}{NAMES[part]}.{kind}"


def metadata(path):
    """(count, bytes) of the key-value part of a GGUF file, set to F16 weights."""
    with pathlib.Path(path).open("rb") as f:
        def read(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def skip(kind):
            if kind == ARRAY:
                inner, n = read("I"), read("Q")
                if inner in SIZES:
                    f.seek(SIZES[inner] * n, 1)
                else:
                    for _ in range(n):
                        skip(inner)
            else:
                f.seek(read("Q") if kind == STRING else SIZES[kind], 1)

        if f.read(4) != b"GGUF" or read("I") != 3:
            raise RuntimeError(f"{path} is not a GGUF version 3 file")
        read("Q")
        count, kept = read("Q"), []
        for _ in range(count):
            start = f.tell()
            key, kind = f.read(read("Q")), read("I")
            value = f.tell()
            skip(kind)
            end = f.tell()
            f.seek(start)
            raw = f.read(end - start)
            if key == b"general.alignment":
                continue   # the default, ALIGN, is what this file is written with
            if key == b"general.file_type":
                raw = raw[:value - start] + struct.pack("<I", F16)
            kept.append(raw)
        return len(kept), b"".join(kept)


def padded(raw):
    return raw + bytes(-len(raw) % ALIGN)


def text(x):
    return struct.pack("<Q", len(x.encode())) + x.encode()


def pair(key, value):
    """One key with its value, a string or a number, as GGUF stores it."""
    return text(key) + (struct.pack("<I", STRING) + text(value) if isinstance(value, str) else struct.pack("<If", FLOAT32, value))


def to_gguf(like, checkpoint_dir, output, package=None):
    """Write the merged checkpoint in checkpoint_dir to output, with the metadata
    of the GGUF file like, and each entry of package as semutils.<key>. Matrices are
    stored as F16, vectors as F32."""
    output = pathlib.Path(output)
    if output.exists():
        raise RuntimeError(f"{output} exists")
    count, keys = metadata(like)
    added = [pair(f"semutils.{k}", v) for k, v in (package or {}).items()]
    part = output.with_name(output.name + ".part")
    with safe_open(pathlib.Path(checkpoint_dir) / "model.safetensors", "pt") as weights:
        table, at, order = b"", 0, []
        for name in weights.keys():  # noqa: SIM118 - safe_open is not a dict
            shape = weights.get_slice(name).get_shape()
            kind = F16 if len(shape) > 1 else F32
            new = gguf_name(name).encode()
            table += struct.pack("<Q", len(new)) + new + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape[::-1], kind, at)
            size = TYPES[kind].itemsize
            for n in shape:
                size *= n
            at += size + -size % ALIGN
            order.append((name, kind))
        with part.open("wb") as f:
            f.write(padded(b"GGUF" + struct.pack("<IQQ", 3, len(order), count + len(added)) + keys + b"".join(added) + table))
            for name, kind in order:
                f.write(padded(weights.get_tensor(name).to(torch.float32).to(TYPES[kind]).contiguous().numpy().tobytes()))
    os.replace(part, output)
