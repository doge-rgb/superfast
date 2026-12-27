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
    def test_affine_metrics_require_positive_identification(self):
        before = dict.fromkeys(bench.COUNTERS + bench.BUSY, 0)
        before.update(spec_mode="dflash2-tree", ll12_routed_bytes=0, model_bytes_mapped=1024)
        after = dict(before, emitted_tokens_total=8)
        data = dict(strategy=before["spec_mode"], metrics_before=before, metrics_after=after,
                    batches={"sample": {"requests": [{"completion_tokens": 8}]}})
        with self.assertRaises(ValueError):
            bench.check_metrics(data)
        before["quant_affine"] = after["quant_affine"] = True
        self.assertEqual(bench.check_metrics(data)["emitted_tokens_total"], 8)
        for key in (*bench.LL12, "bf16_fallback_dispatches", "model_bytes_mapped", "emitted_tokens_total"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bench.check_metrics(dict(data, metrics_after=dict(after, **{key: after[key] + 1})))

    def test_portable_plan(self):
        # A portable plan is exactly the fixed prefix of the archived core
        # plan. Pin the digest to catch order, whitespace and sampling drift.
        tag = "m5-1227-1448"
        with patch.object(bench, "filler", side_effect=AssertionError("host Python corpus accessed")):
            portable = bench.workloads(tag, [], False, "portable")
            groups = bench.manifest(portable)
            self.assertEqual(groups, bench.manifest(bench.workloads(tag, [42], False, "portable")))
            self.assertEqual((len(groups), sum(map(len, portable.values()))), (23, 45))
            self.assertEqual(bench.digest(groups), "f97eebd8a466fd06e7b3e5969dda5a238c4b963e83a9f83dc21017c1c73631ef")
            for suite, expected in (
                    ("c16", "7f0eee555f5b6a101375ec7e135e2f7c5ba5ed4f773c7a494c0793d65c6522ee"),
                    ("long128", "089d797e06f64a6baac9df591419d7039f24e637c7309cfb638c6ea235b869ac")):
                self.assertEqual(bench.digest(bench.manifest(bench.workloads(tag, [], False, suite))), expected)
        with patch.object(bench, "filler", return_value="local corpus"):
            core = bench.manifest(bench.workloads(tag, [8000, 32000], False))
        self.assertEqual(core[:-4], groups)
        self.assertEqual([name for name, _ in core[-4:]],
                         ["llm/8000/cold", "llm/8000/warm", "llm/32000/cold", "llm/32000/warm"])

    def test_portable_prompts_match_http_fixture(self):
        original = json.loads((bench.GOLDEN / "http_prompts.json").read_bytes())
        for name in ("story", "code"):
            self.assertEqual(bench.FIXTURE[name]["prompt"], original[name])
        self.assertEqual(bench.FIXTURE["sf"]["prompts"][:8], original["batch"])
        self.assertEqual(bench.FIXTURE["documents"]["questions"], original["questions"])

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
