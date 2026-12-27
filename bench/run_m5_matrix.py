#!/usr/bin/env python3
"""Run isolated, sequential macOS measurements with the original oMLX sandbox."""
import argparse
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'qwen4-35b-local'
SOURCES = ('settings.json', 'model_settings.json')
RUNS = {
    'omlx0': ('omlx', 'none', 'core'),
    'none': ('sf', 'none', 'core'),
    'omlx1': ('omlx', 'mtp', 'core'),
    'mtp': ('sf', 'mtp', 'core'),
    'tree': ('sf', 'dflash2-tree', 'core'),
    'c16': ('sf', 'dflash2-tree', 'c16'),
    'omlx128': ('omlx', 'mtp', 'long128'),
    'tree128': ('sf', 'dflash2-tree', 'long128'),
}
DEFAULT_RUNS = tuple(RUNS)
RUNS.update({f'q8_{suite}': ('sf', 'dflash2-tree', suite) for suite in ('portable', 'c16', 'long128')})
libproc = ctypes.CDLL('/usr/lib/libproc.dylib')


def sample(pid):
    # macOS rusage_info_v0 from sys/resource.h, including the leading UUID
    buf = (ctypes.c_uint64 * 12)()
    if libproc.proc_pid_rusage(pid, 0, ctypes.byref(buf)):
        return {}
    swap = subprocess.check_output(['sysctl', '-n', 'vm.swapusage'], text=True)
    return dict(rss=buf[8], footprint=buf[9], pageins=buf[6],
                swap_mib=float(re.search(r'used =\s*([0-9.]+)M', swap)[1]))


def assert_idle():
    for port in (8000, 18080):
        with socket.socket() as s:
            if s.connect_ex(('127.0.0.1', port)) == 0:
                raise RuntimeError(f'Port {port} in use, leaving the listener alone')


def prepare_omlx(llm, directory, backup, mode):
    res = llm / 'runtime/oMLX-0.8.5/oMLX.app/Contents/Resources'
    home = res / 'Python/cpython-3.11'
    site = res / 'Python/framework-mlx-base/lib/python3.11/site-packages'
    py = home / 'bin/python3'
    for name in SOURCES:
        shutil.copy2(backup / name, directory / name)
    path = directory / 'settings.json'
    cfg = json.loads(path.read_bytes())
    models = str(directory / 'models')
    cfg['model'].update(model_dir=models, model_dirs=[models])
    cfg['cache']['ssd_cache_dir'] = str(directory / 'cache')
    cfg['logging']['log_dir'] = str(directory / 'logs')
    assert cfg['scheduler']['max_concurrent_requests'] == 8 and cfg['cache']['enabled']
    path.write_text(json.dumps(cfg))
    for sub in ('home', 'hf-home', 'cache', 'logs'):
        (directory / sub).mkdir()
    env = dict(os.environ, MONITOR='0', PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1',
               HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', PYTHONHOME=str(home),
               PYTHONPATH=f'{res}:{site}', HOME=str(directory / 'home'), HF_HOME=str(directory / 'hf-home'))
    subprocess.run([py, '-P', llm / 'omlx-settings.py', '--base', directory, '--weights',
                    llm / 'models/Qwen4-35B-A3B-Uncensored', '--name', 'qwen4-35b-a3b-uncensored',
                    '--alias', MODEL, '--mtp', str(int(mode == 'mtp')), '--ple-offload', '1',
                    '--context', '1048576'], cwd=directory, env=env, check=True)
    command = ['/usr/bin/sandbox-exec', '-f', llm / 'omlx.sb', '-D', f'HOME={Path.home()}',
               '-D', f'HERE={llm}', py, '-P', '-m', 'omlx.cli', 'serve', '--base-path', directory,
               '--model-dir', models, '--host', '127.0.0.1', '--port', '8000', '--headless', '--no-hf-cache']
    return command, env, directory


def stop(proc):
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=45)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


def serve(args, key, backup, directory):
    engine, mode, suite = RUNS[key]
    sf = engine == 'sf'
    base = 'http://127.0.0.1:' + ('18080' if sf else '8000')
    out = args.out / (key + '.json')
    if out.exists() or out.with_suffix('.partial.json').exists():
        raise FileExistsError(str(out))
    if sf:
        cmd = [ROOT / 'scripts/serve-m5-qwen4.sh', mode]
        if key.startswith('q8_'):
            cmd.extend(['--pack', 'models/qwen4-atomicchat-8bit.sfpack',
                        '--draft', 'models/qwen4-dflash2-bf16.sfpack',
                        '--tokenizer', args.llm / 'models/Qwen4-35B-A3B-Uncensored-MLX-AD-8bit/tokenizer.json'])
        if suite == 'c16':
            cmd.extend(['--max-slots', '16'])
        env = dict(os.environ, PORT='18080', KV_POOL_TOKENS='524288')
        cwd = ROOT
    else:
        cmd, env, cwd = prepare_omlx(args.llm, directory, backup, mode)

    def get(route, timeout=5):
        with urlopen(base + route, timeout=timeout) as r:
            return json.load(r)

    def info():
        if sf:
            return get('/metrics')
        status = get('/api/status')
        return {k: v for k, v in status.items() if k in (
            'version', 'models_loaded', 'model_memory_used', 'model_memory_max',
            'total_requests', 'total_completion_tokens', 'total_cached_tokens', 'active_requests')}

    report = dict(tag=args.tag, name=key, mode=mode, suite=suite, engine=engine, samples=[],
                  started_utc=datetime.now(timezone.utc).isoformat())
    client = proc = None
    last = -5

    def record(force=False):
        nonlocal last
        elapsed = time.monotonic() - start
        if force or elapsed - last >= 2:
            last = elapsed
            row = sample(proc.pid)
            if row:
                report['samples'].append(dict(t=round(elapsed, 3), **row))

    assert_idle()
    with (args.out / (key + '.server.log')).open('w') as log:
        print(datetime.now(), 'starting', key, flush=True)
        start = time.monotonic()
        try:
            proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            while proc.poll() is None and time.monotonic() - start < 300:
                record()
                try:
                    h = get('/health', .75)
                except OSError:
                    time.sleep(.1)
                    continue
                report['health_s'] = round(time.monotonic() - start, 3)
                if sf:
                    assert h['spec_mode'] == mode and h['max_slots'] == (16 if suite == 'c16' else 8)
                    if key.startswith('q8_'):
                        caps = h['capabilities']
                        if (not h['loaded'] or h['kv_pool_tokens'] != 524288 or 'mtp' in caps
                                or not {'quant_affine', 'dflash2', 'radix_cache'}.issubset(caps)):
                            raise RuntimeError(f'Wrong Q8 service configuration: {h}')
                else:
                    assert h['engine_pool']['loaded_count'] == 1
                break
            else:
                raise RuntimeError('Startup failed. Check server log.')
            record(True)
            report['before'] = info()
            print(key, 'health', report['health_s'], 's', flush=True)
            call = [sys.executable, '-B', '-u', ROOT / 'bench/paired_m5.py', 'run', '--base-url', base, '--tag', args.tag,
                    '--strategy', mode, '--out', out, '--model', MODEL]
            if suite != 'core':
                call.extend(['--suite', suite])
            if sf:
                call.append('--metrics')
            client = subprocess.Popen(call, cwd=ROOT)
            while client.poll() is None:
                if proc.poll() is not None:
                    raise RuntimeError('Server exited during workload')
                record()
                time.sleep(.2)
            record(True)
            report['after'] = info()
            report['exit'] = client.returncode
            if client.returncode:
                raise RuntimeError(f'{key} failed')
            if not sf:
                config = json.loads((directory / SOURCES[0]).read_bytes())
                m = json.loads((directory / SOURCES[1]).read_bytes())['models']['qwen4-35b-a3b-uncensored']
                assert m['mtp_enabled'] == (mode == 'mtp') and m['qwen4_ple_ssd_offload']
                assert config['cache']['ssd_cache_dir'] == str(directory / 'cache')
                report['isolated_cache_files'] = sum(p.is_file() for p in (directory / 'cache').rglob('*'))
        finally:
            stop(client)
            stop(proc)
            report['elapsed_s'] = round(time.monotonic() - start, 3)
            (args.out / (key + '.resources.json')).write_text(json.dumps(report, separators=(',', ':')))
        assert_idle()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--llm', type=Path, default=Path('/Users/ben/llm'))
    p.add_argument('--tag', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--runs', nargs='+', choices=RUNS, default=DEFAULT_RUNS)
    args = p.parse_args()
    args.llm = args.llm.resolve()
    args.out = args.out.resolve()
    args.out.mkdir(exist_ok=True, parents=True)
    original = args.llm / 'omlx'
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    if all(RUNS[key][0] == 'sf' for key in args.runs):
        for key in args.runs:
            serve(args, key, None, None)
        return
    # Original files are never opened for writing. Keep backups through final comparison.
    with tempfile.TemporaryDirectory(prefix='m5_originals_') as tmp:
        backup = Path(tmp)
        for f in SOURCES:
            shutil.copy2(original / f, backup / f)
        try:
            for key in args.runs:
                if RUNS[key][0] == 'omlx':
                    with tempfile.TemporaryDirectory(prefix='bench_tmp_cache_', dir=original) as work:
                        serve(args, key, backup, Path(work))
                else:
                    serve(args, key, backup, None)
        finally:
            for f in SOURCES:
                if (original / f).read_bytes() != (backup / f).read_bytes():
                    raise RuntimeError(f'Unexpected external change to {f}')
            print('Original settings match both backups byte for byte.', flush=True)


if __name__ == '__main__':
    main()
