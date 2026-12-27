"""Exercise affine pack jobs on a tiny safetensors shard, without Metal."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pack import sf_pack_qwen4 as pack


class TestAffinePack(unittest.TestCase):
    def check_pack(self, root, bits, override, expect_swizzle):
        # Five experts exercise a short final batch. Concatenation must be
        # gate[e], up[e] for each expert, never all gates followed by all ups.
        experts, rows, cols = 5, 8, 128
        header, payload = {}, bytearray()
        expected = {}

        def tensor(name, dtype, shape, data):
            start = len(payload)
            payload.extend(data)
            header[name] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(payload)])

        for i, name in enumerate(("lm_head", "gate", "up")):
            dims = (rows,) if i == 0 else (experts, rows)
            count = 1 if i == 0 else experts
            size = rows * cols * bits // 8
            parts = [bytes((17*j + 7*e + 61*i) % 256 for j in range(size)) for e in range(count)]
            scales = [struct.pack("<H", 0x3B00 + 37*i + j) for j in range(count*rows*2)]
            biases = [struct.pack("<H", 0xBF00 + 37*i + j) for j in range(count*rows*2)]
            tensor(name + ".weight", "U32", (*dims, cols*bits//32), b"".join(parts))
            tensor(name + ".scales", "BF16", (*dims, cols//64), b"".join(scales))
            tensor(name + ".biases", "BF16", (*dims, cols//64), b"".join(biases))
            sb = b"".join(s+b for s, b in zip(scales, biases))
            expected[name] = [(part, sb[e*64:(e+1)*64]) for e, part in enumerate(parts)]

        encoded = json.dumps(header).encode()
        encoded += b" " * (-len(encoded) % 8)
        (root / "model.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)

        def plan_fixture(repo, planner):
            head = pack.resolve_linear_or_raw(repo, "lm_head", (rows, cols))
            planner.add_2d_group([("lm_head", pack.ROLE["SF_ROLE_LM_HEAD"], head)], -1)
            parts = [pack.resolve_linear_or_raw(repo, key, (experts, rows, cols)) for key in ("gate", "up")]
            planner.add_3d_moe("experts", pack.ROLE["SF_ROLE_MOE_EXPERTS_GATE_UP"], 0, parts)
            return bits, 64

        path = root / "test.sfpack"
        with patch.object(pack, "plan_qwen4_target", plan_fixture):
            pack.build_sfpack(root, None, path, threads=2, moe_swizzle=override)
        data = path.read_bytes()
        h = pack.CSfPackHeader.from_buffer_copy(data)
        self.assertEqual(h.total_file_bytes, len(data))
        self.assertEqual(h.num_tensors, 2)
        table = data[h.table_offset:h.table_offset+512]
        self.assertEqual(bytes(h.table_sha256), hashlib.sha256(data[:96] + table).digest())
        matrices = [expected["lm_head"],
                    [v for pair in zip(expected["gate"], expected["up"]) for v in pair]]
        for d, parts, swizzle in zip((pack.CSfTensorDesc * 2).from_buffer_copy(table),
                                     matrices, (True, expect_swizzle)):
            w, sb = (b"".join(items) for items in zip(*parts))
            self.assertEqual(data[d.data_offset:d.data_offset+d.data_nbytes], w)
            self.assertEqual(data[d.sb_offset:d.sb_offset+d.sb_nbytes], sb)
            self.assertEqual(bytes(d.sha256), hashlib.sha256(w).digest())
            self.assertEqual(bool(d.flags & pack.SF_TENSOR_FLAG_HAS_SWIZZLE), swizzle)
            self.assertEqual(d.swizzled_nbytes, len(w) if swizzle else 0)
            if swizzle:
                # Invert the register-direct lane mapping, independently of C++.
                view = data[d.swizzled_offset:d.swizzled_offset+d.swizzled_nbytes]
                def code(buf, index):
                    return buf[index*bits//8] >> (index*bits % 8) & ((1 << bits)-1)
                for n in range(rows * len(parts)):
                    for k in range(cols):
                        lane = (k%8//4)*16 + (n%8//4)*8 + (k%4)*2 + (n%4//2)
                        tile_k = 128 // bits
                        tile = (n//8)*cols*8 + (k//tile_k)*tile_k*8
                        index = tile + lane*(32//bits) + (k%tile_k//8)*2 + n%2
                        self.assertEqual(code(view, index), code(w, n*cols+k))

    def test_swizzle_policy_and_payloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            for bits, override, expected in ((8, None, False), (8, True, True),
                                             (4, None, True), (4, False, False)):
                with self.subTest(bits=bits, override=override):
                    self.check_pack(Path(tmp), bits, override, expected)


if __name__ == "__main__":
    unittest.main()
