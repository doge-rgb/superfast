"""Check tokenizer discovery with an isolated home and a server stub."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class TestM5Launcher(unittest.TestCase):
    def test_home_tokenizers(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=repo / "build", prefix="launcher ") as tmp:
            home = Path(tmp)
            server = home / "show arguments"
            server.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
            server.chmod(0o700)
            env = dict(HOME=tmp, BIN=str(server), PATH=os.environ["PATH"])
            for pack, suffix, name in (
                ("qwen4-bf16-ll12.sfpack", "", "tiktoken.model"),
                ("qwen4-atomicchat-8bit.sfpack", "-MLX-AD-8bit", "tokenizer.json"),
            ):
                with self.subTest(pack=pack):
                    source = home / "llm/models" / ("Qwen4-35B-A3B-Uncensored" + suffix)
                    source.mkdir(parents=True)
                    (source / name).touch()
                    argv = subprocess.check_output(
                        ["bash", "scripts/serve-m5-qwen4.sh", "--pack", home / pack],
                        cwd=repo, env=env, text=True,
                    ).splitlines()
                    self.assertEqual(argv.count("--tokenizer"), 1)
                    self.assertEqual(argv[argv.index("--tokenizer") + 1], str(source / name))


if __name__ == "__main__":
    unittest.main()
