"""to_gguf on a made-up checkpoint. Needs torch and safetensors, so it skips without them:
uv run --with torch --with safetensors --with numpy python -m unittest tests.test_to_gguf"""
import pathlib
import struct
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
try:
    import torch
    from safetensors.torch import save_file

    import to_gguf
except ImportError:
    raise unittest.SkipTest("needs torch and safetensors") from None


def text(x):
    return struct.pack("<Q", len(x)) + x.encode()


KEYS = [text("general.architecture") + struct.pack("<I", 8) + text("qwen3"),
        text("general.alignment") + struct.pack("<II", 4, 64),
        text("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + text("a") + text("bc"),
        text("general.file_type") + struct.pack("<II", 4, 15),
        text("qwen3.block_count") + struct.pack("<II", 4, 1)]


def tensors(raw, at):
    """{name: (dims, type, bytes from its offset)} of a file whose table starts at at."""
    count, found = struct.unpack_from("<Q", raw, 8)[0], {}
    for _ in range(count):
        size = struct.unpack_from("<Q", raw, at)[0]
        name = raw[at + 8:at + 8 + size].decode()
        at += 8 + size
        dims = struct.unpack_from("<I", raw, at)[0]
        *shape, kind, offset = struct.unpack_from(f"<{dims}QIQ", raw, at + 4)
        at += 4 + 8 * dims + 12
        found[name] = (shape, kind, offset)
    start = at + -at % 32
    return {n: (s, k, raw[start + o:]) for n, (s, k, o) in found.items()}


class ToGguf(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)
        self.like, self.out = self.dir / "like.gguf", self.dir / "out.gguf"
        self.like.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 7, len(KEYS)) + b"".join(KEYS) + b"old tensors")
        self.weights = {"model.embed_tokens.weight": torch.arange(6, dtype=torch.bfloat16).reshape(2, 3),
                        "model.layers.0.self_attn.q_norm.weight": torch.tensor([0.5, 2.0, 3.0]),
                        "model.layers.0.mlp.down_proj.weight": torch.full((3, 2), 1.5)}

    def write(self):
        save_file(self.weights, self.dir / "model.safetensors")
        to_gguf.to_gguf(self.like, self.dir, self.out)
        return self.out.read_bytes()

    def test_metadata_is_copied_but_for_the_weights_type(self):
        raw = self.write()
        keys = KEYS[0] + KEYS[2] + text("general.file_type") + struct.pack("<II", 4, 1) + KEYS[4]
        self.assertEqual(raw[:24 + len(keys)], b"GGUF" + struct.pack("<IQQ", 3, 3, 4) + keys)

    def test_the_package_is_added_to_the_metadata(self):
        save_file(self.weights, self.dir / "model.safetensors")
        to_gguf.to_gguf(self.like, self.dir, self.out, {"question": "gleich? é", "sure": 0.5})
        raw = self.out.read_bytes()
        added = text("semutils.question") + struct.pack("<I", 8) + struct.pack("<Q", 10) + "gleich? é".encode() + text("semutils.sure") + struct.pack("<If", 6, 0.5)
        keys = KEYS[0] + KEYS[2] + text("general.file_type") + struct.pack("<II", 4, 1) + KEYS[4] + added
        self.assertEqual(raw[:24 + len(keys)], b"GGUF" + struct.pack("<IQQ", 3, 3, 6) + keys)
        self.assertEqual(struct.unpack_from("<6e", tensors(raw, 24 + len(keys))["token_embd.weight"][2]), (0, 1, 2, 3, 4, 5))

    def test_each_weight_arrives_under_its_new_name(self):
        raw = self.write()
        got = tensors(raw, 24 + sum(map(len, KEYS)) - len(KEYS[1]))
        self.assertEqual({n: (s, k) for n, (s, k, _) in got.items()},
                         {"token_embd.weight": ([3, 2], 1), "blk.0.attn_q_norm.weight": ([3], 0), "blk.0.ffn_down.weight": ([2, 3], 1)})
        self.assertEqual(struct.unpack_from("<6e", got["token_embd.weight"][2]), (0, 1, 2, 3, 4, 5))
        self.assertEqual(struct.unpack_from("<3f", got["blk.0.attn_q_norm.weight"][2]), (0.5, 2, 3))
        self.assertEqual(struct.unpack_from("<6e", got["blk.0.ffn_down.weight"][2]), (1.5,) * 6)

    def test_a_weight_it_does_not_know_leaves_no_file(self):
        self.weights["model.layers.0.self_attn.lora_A.weight"] = torch.zeros(2, 2)
        with self.assertRaisesRegex(RuntimeError, "no GGUF name"):
            self.write()
        self.assertFalse(self.out.exists())

    def test_it_does_not_overwrite(self):
        self.write()
        with self.assertRaisesRegex(RuntimeError, "exists"):
            to_gguf.to_gguf(self.like, self.dir, self.out)

    def test_another_format_is_refused(self):
        self.like.write_bytes(b"GGML" + bytes(40))
        with self.assertRaisesRegex(RuntimeError, "not a GGUF"):
            self.write()


if __name__ == "__main__":
    unittest.main()
