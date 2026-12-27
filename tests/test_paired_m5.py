"""Offline regression tests for the Phase B comparison contract."""
import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch, Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import paired_m5 as bench


class PairedM5Test(unittest.TestCase):
    def compare(self, name="sf/code/1", force=False, prompt=8000, hits=(0, 0),
                strict_output=False, strict_cache=False, **changed):
        request = bench.body([bench.user("fixture")], 10, force)
        groups = {name: [request]}

        def result(side):
            row = dict(request_sha256=bench.digest(request), messages_sha256=bench.digest(request["messages"]),
                       prompt_tokens=prompt, cached_tokens=hits[side], finish_reason="length",
                       completion_tokens=10, output={"content": "开头🍏", "reasoning_content": ""})
            if side:
                row.update(changed)
            row["output_sha256"] = bench.digest(row["output"])
            batch = dict(requests=[row], wall_tps=10+side*10, median_ttft_s=2-side, sum_decode_tps=4+side*2)
            data = dict(tag="test", context=[8000], smoke=False, version=1, strategy="mtp",
                        batches={name: batch}, plan_sha256=bench.digest(bench.manifest(groups)))
            path = Mock()
            path.read_text.return_value = json.dumps(data)
            return path

        args = SimpleNamespace(baseline=result(0), candidate=result(1), strict_output=strict_output,
                               strict_cache=strict_cache, cross_mode=False)
        out = io.StringIO()
        with patch.object(bench, "workloads", return_value=groups), contextlib.redirect_stdout(out):
            rc = bench.compare(args)
        report = json.loads(out.getvalue())
        batch = report["batches"][name]
        self.assertEqual(rc == 0, batch["comparable"])
        self.assertEqual(rc == 0, "wall_speedup" in batch)
        return report, batch

    def test_natural_eos_and_divergence(self):
        change = dict(output={"content": "开头🍊", "reasoning_content": ""}, completion_tokens=7,
                      finish_reason="stop")
        report, batch = self.compare(**change)
        self.assertEqual(report["exact_output_matches"], 0)
        self.assertEqual(report["median_decode_tps"], [{"code": 4}, {"code": 6}])
        pair = batch["quality"][0]
        self.assertEqual(pair["common_prefix_chars"], 2)
        self.assertEqual(pair["completion_tokens_delta"], -3)
        self.assertEqual((batch["wall_speedup"], batch["decode_speedup"], batch["ttft_speedup"]), (2, 1.5, 2))
        self.assertFalse(self.compare(strict_output=True, **change)[1]["comparable"])

    def test_forced_lengths_and_strict_output(self):
        change = dict(output={"content": "开头🍏X", "reasoning_content": ""})
        batch = self.compare(force=True, prompt=24, hits=(0, 4), **change)[1]
        self.assertTrue(batch["comparable"])
        self.assertEqual(batch["quality"][0]["common_prefix_chars"], 3)
        self.assertFalse(self.compare(force=True, strict_output=True, **change)[1]["comparable"])
        self.assertTrue(self.compare(force=True, strict_output=True)[1]["comparable"])
        for invalid in (dict(prompt_tokens=7000), dict(completion_tokens=9), dict(finish_reason="error"),
                        dict(output={"content": "", "reasoning_content": ""})):
            self.assertFalse(self.compare(force=True, **invalid)[1]["comparable"])

    def test_cache_thresholds(self):
        for prompt, hit, valid in ((8000, 4, True), (8000, 63, True), (8000, 64, False),
                                   (1000, 19, True), (1000, 20, False)):
            self.assertEqual(self.compare("sf/long/cold", prompt=prompt, hits=(0, hit))[1]["comparable"], valid)
        for state in ("warm", "repeat", "reask", "change_1", "change_2", "follow_up"):
            self.assertTrue(self.compare("sf/long/"+state, hits=(8000, 4000))[1]["comparable"])
            self.assertFalse(self.compare("sf/long/"+state, hits=(3999, 8000))[1]["comparable"])
        self.assertTrue(self.compare("sf/long/cold", hits=(None, 0))[1]["comparable"])
        self.assertFalse(self.compare("sf/long/cold", hits=(None, 0), strict_cache=True)[1]["comparable"])


if __name__ == "__main__":
    unittest.main()
