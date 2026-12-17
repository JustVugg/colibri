"""Measure three Metal wait policies on the same local Qwen4 GGUF and cache the trials."""
import argparse
import contextlib
import fcntl
import platform
import re
import shutil
import sys
import plistlib
import itertools
import hashlib
import json
import math
import os
import selectors
import statistics
import subprocess
import tempfile
import threading
import time
from pathlib import Path


POLICIES = {
    'standard': (0, 0),
    'balanced': (0, 3000),
    'keepalive': (200, 0),
}
TRIAL_ORDER = [mode for order in itertools.permutations(POLICIES) for mode in order]


def policy_env(mode):
    keep, poll = POLICIES[mode]
    return dict(Q38_METAL_KEEPALIVE_MS=str(keep), Q38_METAL_POLL_US=str(poll),
                Q38_METAL_POLL_STEP_US='25')


@contextlib.contextmanager
def power_samples(meter):
    samples = []
    try:
        process = subprocess.Popen([meter, 'pipe', '-i', '500'], stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, text=True)
    except OSError:
        yield samples
        return
    def collect():
        try:
            for line in process.stdout:
                packet = json.loads(line)
                watts = packet['cpu_power'] + packet['gpu_power']
                if math.isfinite(watts) and watts >= 0:
                    samples.append((time.monotonic(), watts))
        except (ValueError, KeyError, TypeError):
            return
    thread = threading.Thread(target=collect, daemon=True)
    thread.start()
    try:
        yield samples
    finally:
        process.terminate()
        try:
            process.wait(3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        thread.join()
        process.stdout.close()


def trial(engine, model, cap, env, prompt, mode, tokens, meter):
    # Earlier evidence scripts pass the keep-alive window directly.
    if mode in (0, 200):
        mode = 'keepalive' if mode else 'standard'
    env = dict(env, SNAP=str(model), TOK=str(model/'tokenizer.json'), **policy_env(mode),
               N_NEW=str(tokens), TEMP='0', COLI_TEMP='0', SEED='1')
    for key in ('SERVE', 'NOSTREAM', 'OPENAI'):
        env.pop(key, None)
    first = last = None
    digest = hashlib.sha256()
    with tempfile.TemporaryFile() as logs, power_samples(meter) as samples:
        proc = subprocess.Popen([engine, str(cap), '8', prompt], env=env, stdout=subprocess.PIPE, stderr=logs)
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                while True:
                    if not selector.select(180):
                        raise RuntimeError('Qwen4 decode timed out')
                    piece = os.read(proc.stdout.fileno(), 8192)
                    if not piece:
                        break
                    now = time.monotonic()
                    first = now if first is None else first
                    last = now
                    digest.update(piece)
            proc.wait(timeout=10)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()
        logs.seek(0)
        log = logs.read()
    if (proc.returncode or not first or last == first or b'decode on the GPU:' not in log
            or f'for {tokens} tokens)'.encode() not in log
            or (mode == 'balanced' and b'polled waits, every 25 us for up to 3000 us' not in log)
            or (mode == 'keepalive' and b'keep-alive 200 ms ready' not in log) or b'keep-alive failed' in log):
        raise RuntimeError('incomplete Qwen4 Metal trial: '+log[-450:].decode(errors='replace'))
    span = last-first
    joules = covered = 0.0
    for (a, _), (b, watts) in zip(samples, samples[1:]):
        dt = max(0.0, min(b,last)-max(a,first))
        if b-a <= 1.5:
            joules += watts*dt
            covered += dt
    speed = (tokens-1)/span
    energy = joules/covered/speed if covered >= .9*span and joules>0 else None
    return dict(mode=mode, keep=POLICIES[mode][0], tokens=tokens, tok_s=speed, joules_token=energy,
                power_coverage=covered/span, output=digest.hexdigest())


def stamp(path):
    path = path.resolve(strict=True)
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


def profile_key(engine, model, cap, env, meter):
    device = plistlib.loads(subprocess.check_output(
        ['/usr/sbin/ioreg', '-rd1', '-c', 'IOPlatformExpertDevice', '-a']))[0]
    spec = json.loads((model/'gguf.json').read_text())
    shard = model / spec['gguf']
    split = re.fullmatch(r'(.+)-(\d{5})-of-(\d{5})\.gguf', shard.name)
    shards = [shard] if not split else [
        shard.with_name(f'{split[1]}-{i:05d}-of-{split[3]}.gguf')
        for i in range(1, int(split[3])+1)]
    paths = [engine, model/'config.json', model/'gguf.json', model/'tokenizer.json', *shards]
    tuning = sorted((k,v) for k,v in env.items() if k.startswith(('Q38_', 'OMP_', 'COLI_'))
                    and k not in policy_env('standard'))
    fields = [2, device['IOPlatformUUID'], platform.mac_ver()[0], cap, tuning,
              [stamp(p) for p in paths], stamp(Path(meter)) if shutil.which(meter) else None]
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest()


def calibrate(args, env, meter):
    key = profile_key(args.engine, args.model, args.cap, env, meter)
    root = args.cache
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    dest = root / (key+'.json')
    with (root/(key+'.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not args.refresh and dest.exists():
            try:
                rows = json.loads(dest.read_text())['trials']
                if ([r['mode'] for r in rows] == TRIAL_ORDER and
                    len({r['output'] for r in rows}) == 1 and
                    all(math.isfinite(r['tok_s']) and r['tok_s'] > 0 and
                        (r['joules_token'] is None or math.isfinite(r['joules_token']) and r['joules_token'] > 0)
                        for r in rows)):
                    print('Using cached profile', file=sys.stderr)
                    return rows
            except (ValueError, KeyError, TypeError):
                pass
        rows = []
        with tempfile.TemporaryDirectory() as tmp:
            prompt = Path(tmp)/'prompt.txt'
            prompt.write_text('<|im_start|>user\nDescribe how rain forms and explain the water cycle in detail.<|im_end|>\n<|im_start|>assistant\n')
            for mode in TRIAL_ORDER:
                rows.append(trial(args.engine, args.model, args.cap, env, prompt, mode, 160, meter))
        if len({r['output'] for r in rows}) != 1:
            raise RuntimeError('Generated text differs between calibration trials')
        with tempfile.NamedTemporaryFile(mode='w', dir=root, delete=False) as f:
            json.dump({'trials':rows},f)
        os.replace(f.name,dest)
        return rows


def select_mode(rows, priority):
    if priority == 'balanced':
        return 'balanced'
    field = 'joules_token' if priority == 'energy' else 'tok_s'
    if any(row[field] is None for row in rows):
        return 'standard'
    scores = {mode: statistics.median(r[field] for r in rows if r['mode'] == mode)
              for mode in POLICIES}
    best = min if priority == 'energy' else max
    return best(scores, key=scores.get)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, default=Path(__file__).resolve().parents[1]/'qwen38')
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--cap', type=int, required=True)
    parser.add_argument('--priority', choices=['energy','balanced','speed'], default='energy')
    parser.add_argument('--cache', type=Path, default=Path.home()/'Library/Caches/colibri/qwen4-metal')
    parser.add_argument('--refresh', action='store_true')
    parser.add_argument('--meter', default='macmon')
    parser.add_argument('--run', metavar='PROMPT_FILE', type=Path)
    args = parser.parse_args()
    if platform.system() != 'Darwin' or platform.machine() != 'arm64' or args.cap < 1:
        parser.error('requires native Apple Silicon and a positive cache cap')
    args.engine, args.model = args.engine.resolve(), args.model.resolve()
    meter = shutil.which(args.meter) or args.meter
    env = dict(os.environ, COLI_METAL='1', SNAP=str(args.model), TOK=str(args.model/'tokenizer.json'))
    rows = calibrate(args, env, meter)
    mode = select_mode(rows, args.priority)
    settings = policy_env(mode)
    print(json.dumps({'priority': args.priority, 'mode': mode, **{k: int(v) for k, v in settings.items()}, 'trials': rows}), flush=True,
          file=sys.stderr if args.run else sys.stdout)
    if args.run:
        env.update(settings)
        os.execve(args.engine, [str(args.engine),str(args.cap),'8',str(args.run)],env)


if __name__ == '__main__':
    main()
