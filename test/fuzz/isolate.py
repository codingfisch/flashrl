"""Each (config, backend) of test_cuda.py in its own pytest, so a sticky CUDA error fails one case.

python test/fuzz/isolate.py                       # the pinned seeds
python test/fuzz/isolate.py -n 100                # 100 random seeds (nightly), prints --start
python test/fuzz/isolate.py --seeds 15,4242       # given seeds
python test/fuzz/isolate.py --sanitize racecheck  # SANITIZE_CONFIGS (or --seeds/-n) sanitized
"""
import os
import re
import sys
import shutil
import signal
import random
import argparse
import subprocess
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
TEST_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(TEST_DIR))  # common, fuzz.fuzz
from flashrl.jit import CACHE_DIR
from common import CONFIGS
from fuzz.fuzz import FUZZ_PINNED, fuzz_config, fuzz_name, fuzz_seeds
LOG_DIR = CACHE_DIR/'fuzz_logs'
SANITIZER = shutil.which('compute-sanitizer') or '/usr/local/cuda/bin/compute-sanitizer'
SANITIZER_FLAGS = ['--print-limit', '1000', '--show-backtrace', 'device']  # host frames: python/ctypes
SANITIZE_TOOLS = ['memcheck', 'initcheck', 'synccheck', 'racecheck']
# small: the sanitizers' host side is slow (initcheck ~100x on 1024 x 64)
SANITIZE_CONFIGS = ['cartpole', 'continuous', 'selfplay_pong', 'multi_head', 'layers3', 'patches',
                    'sparse']
SANITIZE_TESTS = 'test_stages or test_runs_train'  # every kernel, few repeats
TORCH_HINTS = r'E +(Search for|CUDA kernel errors|For debugging|Compile with)'  # torch's CUDA boilerplate
# sanitizer reports, minus torch's kernels: initcheck flags their vectorized tail loads, and
# --kernel-name-exclude slows the sanitizer >100x. Minus jit.py's flash_kernel misses too, since
# it searches every cubin for each kernel
REPORT_RE = re.compile(r'^========= (?!COMPUTE-SANITIZER|ERROR SUMMARY|RACECHECK SUMMARY|'
                       r'Target application|Error: )'
                       r'(\S.*?)(?: access at |\n=========     at |$)(?:void )?([\w:]*)', re.M)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-n', type=int, default=0, help='random seeds')
    parser.add_argument('--start', type=int, default=random.randrange(10 ** 6), help='first random seed')
    parser.add_argument('--seeds', default='', help='comma-separated seeds')
    parser.add_argument('--sanitize', choices=SANITIZE_TOOLS)
    parser.add_argument('-k', default=None,
                        help='extra pytest -k filter (sanitize default: SANITIZE_TESTS)')
    parser.add_argument('-j', '--jobs', type=int, default=4)
    parser.add_argument('--timeout', type=int, default=1800, help='seconds per case')
    args = parser.parse_args()
    seeds = fuzz_seeds(args.seeds, args.n, args.start)
    if args.n:
        print(f'random seeds: --start {args.start} -n {args.n}')
    if args.sanitize and not seeds:
        units = [(c, b, None) for c in SANITIZE_CONFIGS for b in CONFIGS[c].backends]
    else:
        units = [(fuzz_name(s), b, s) for s in seeds or FUZZ_PINNED for b in fuzz_config(s).backends]
    k = args.k or (SANITIZE_TESTS if args.sanitize else None)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        futures = [(unit, pool.submit(run, *unit, args.sanitize, k, args.timeout)) for unit in units]
        failed = []
        for (config, backend, seed), future in futures:
            fail, summary, errors, log = future.result()
            print(f'{"FAIL" if fail else "ok  "} {config} {backend}: {summary}', flush=True)
            if fail:
                failed.append((config, backend, seed))
                for error in errors:
                    print(f'       {error}')
                print(f'       log: {log}', flush=True)
    print(f'{len(failed)} of {len(units)} cases failed')
    for config, backend, seed in failed:
        prefix = f'FUZZ_SEED={seed} ' if seed is not None else ''
        sanitizer = ''
        if args.sanitize:
            sanitizer = f'PYTORCH_NO_CUDA_MEMORY_CACHING=1 {SANITIZER} --tool {args.sanitize} '
        print(f'  {prefix}{sanitizer}python -m pytest test -k "{select(config, backend, k)}"')
    sys.exit(int(bool(failed)))


def run(config, backend, seed, tool, k, timeout):
    cmd = [sys.executable, '-m', 'pytest', str(TEST_DIR), '-q', '-rf', '--tb=short',
           '-p', 'no:cacheprovider', '--full', '-k', select(config, backend, k)]
    env = dict(os.environ)
    if seed is not None:
        env['FUZZ_SEED'] = str(seed)
    if tool:  # build outside the sanitizer (collection prebuilds)
        subprocess.run(cmd + ['--co'], env=env, capture_output=True, cwd=TEST_DIR.parent)
        cmd = [SANITIZER, '--tool', tool, '--log-file', '/dev/stderr',  # apart from pytest's
               *SANITIZER_FLAGS, *cmd]
        env['PYTORCH_NO_CUDA_MEMORY_CACHING'] = '1'  # else memcheck misses OOB
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, cwd=TEST_DIR.parent,
                            start_new_session=True)  # own process group, so a timeout kills it all
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        out, err = proc.communicate()
        out += f'\nTIMEOUT after {timeout}s'
    suffix = f'-{tool}' if tool else ''
    log = LOG_DIR/f'{config}-{backend}{suffix}.log'
    log.write_text(out + err)
    summary = (out.strip() or 'no output').splitlines()[-1].strip('= ')
    errors = []  # pytest's first 4 distinct error lines
    for line in out.splitlines():
        if line.startswith('E  ') and not re.match(TORCH_HINTS, line) and line not in errors:
            errors.append(line)
    errors = errors[:4]
    reports = Counter()
    for kind, kernel in REPORT_RE.findall(err):
        if not kernel.startswith('at::') and 'cudaErrorSymbolNotFound' not in kind:
            reports[re.sub(r'0x[0-9a-f]+ ', '', kind), kernel] += 1
    for (kind, kernel), n in reports.items():
        errors.append(f'{n}x {kind} in {kernel}' if kernel else f'{n}x {kind}')
    failed = bool(reports) or proc.returncode not in (0, 5)  # 5: nothing selected
    return failed, summary, errors, log


def select(config, backend, k):  # the pytest -k expression of one case
    return f'{config}-{backend}' + (f' and ({k})' if k else '')


if __name__ == '__main__':
    main()
