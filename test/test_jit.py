import os
import re
import torch
import pytest
import ctypes
import hashlib
import subprocess
import flashrl as frl
from pathlib import Path
from functools import cache, partial
from cuda.bindings import driver
from flashrl.env.base import ENV_DIR
from flashrl.jit import CACHE_DIR, host_only, nvcc
from common import CONFIGS, STUB_CONFIGS, make_env, make_net, build_config, struct_offsets
HEADERS = sorted(ENV_DIR.parent.glob('**/*.*h'))  # every .h/.cuh in flashrl
SMEM_LIMIT = torch.cuda.get_device_properties(0).shared_memory_per_block
# 'env_L<n_layers>' runs at the largest n_hidden whose tiny_smem fits: an underestimate won't compile
SMEM_CONFIGS = {'mlp-tiny': ['cartpole_L2', 'cartpole_L5', 'fuzz_L1', 'snake_L1', 'snake_full_L1',
                             'snake_view_L1', 'snake_multi_L1', 'atari_breakout_L1', 'cookie_pixels_L1'],
                'mingru-tiny': ['cartpole_L1', 'cartpole_L5', 'fuzz_L1', 'snake_L1',
                                'snake_view_L1', 'atari_pong_gray16_L2']}
SMEM_CASES = [(config, backend) for backend, configs in SMEM_CONFIGS.items() for config in configs]
STUB_CASES = [(config, backend) for config in STUB_CONFIGS for backend in CONFIGS[config].backends]
METRICS = {}  # 'smem/backend/config_h<n>/slack' and 'gemm/section/name/stat'
GEMM_SRC = Path(__file__).with_name('test_gemm.cu')
GEMM_FLAGS = '-arch=native -use_fast_math -std=c++17 -O3'  # not -split-compile: nondeterministic
GEMM_BUILD = {}


def build(config, backend):
    return frl.flash.cuda.jit_net(*near_limit(config, backend), use_tiny=True)


def builds(cases):  # the stub cases are test_cuda's builds; plus test_gemm.cu's nvcc
    jobs = gemm_build()
    for config, backend in cases:
        if config in CONFIGS:
            jobs.append(partial(build_config, CONFIGS[config], backend))
        else:
            jobs.append(partial(build, config, backend))
    return jobs


@pytest.mark.slow  # --full only: an estimate that changes rarely, at the slowest builds
@pytest.mark.parametrize('config, backend', SMEM_CASES)
def test_tiny_smem(config, backend):
    env, net = near_limit(config, backend)
    cu_lib = load_cubin(str(Path(build(config, backend)._name).with_suffix('.cubin')))
    _, kernels = driver.cuLibraryEnumerateKernels(driver.cuLibraryGetKernelCount(cu_lib)[1], cu_lib)
    attr = driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES
    # the largest static smem of the build's kernels, without CUDA's per-block reserve
    smem = max(driver.cuKernelGetAttribute(attr, k, torch.cuda.current_device())[1] for k in kernels)
    est = frl.flash.cuda.tiny_smem(env, net)
    METRICS[f'smem/{backend}/{config}_h{net.n_hidden}/slack'] = (est - smem) / SMEM_LIMIT  # pessimism
    assert smem <= est, f'n_hidden {net.n_hidden}: {smem} bytes > estimated {est}'


def near_limit(config, backend):
    name, n_layers = config.rsplit('_L', 1)
    cfg = CONFIGS[name]._replace(n_layers=int(n_layers))
    env = make_env(cfg, 64)
    net = make_net(cfg._replace(n_hidden=1), backend, env)
    while True:
        grown = make_net(cfg._replace(n_hidden=net.n_hidden + 1), backend, env)
        if frl.flash.cuda.tiny_smem(env, grown) > SMEM_LIMIT:
            return env, net
        net = grown


@pytest.mark.parametrize('path', HEADERS, ids=[str(p.relative_to(ENV_DIR.parent)) for p in HEADERS])
def test_host_only_source(path):  # no kernel, device body or launch left for g++ to choke on or run
    # host_only's output minus comments and preprocessor lines (#define bodies stay device code)
    src = re.sub(r'//[^\n]*|/\*.*?\*/', '', host_only(path.read_text()), flags=re.S)
    src = src.replace('\\\n', ' ')
    src = '\n'.join(line for line in src.splitlines() if not line.lstrip().startswith('#'))
    assert '<<<' not in src
    kernels = re.findall(r'__global__[^;{]*?(\{ L: |;|\{)', src)
    assert '{' not in kernels, 'a __global__ body survived: its signature breaks a rule in jit.py\'s header'
    device_decls = re.findall(r'__device__[^;{]*?\)\s*(?:\{\}|;|\{)', src)
    devices = [m for m in device_decls if '__host__' not in m]
    assert all(m.endswith(('{}', ';')) for m in devices), 'a __device__ body survived'


def test_host_only_forms():  # the forms host_only must parse, see jit.py's header
    src = '''#define DEV(x) __device__ x
template <i32 A, i32 B>
__global__ void __launch_bounds__(256, 2) tk(Pair<i32, f32> p, const f16 *x, i32 n = 4) {
    if (n) { x[0]; }
}
__device__ __host__ inline i32 both(i32 a) { return a + 1; }
__device__ __forceinline__ f32 dev(f32 a, Pair<i32, i32> q) {
    return a * 2.f;
}
__device__ f32 table[4];
__global__ void decl(i32 a);
__global__ void plain(void) { }
static void host(f16 *x, i32 n) {
    tk<1, 2><<<dim3(n, 2), 256>>>(Pair<i32, f32>{}, x, n);
    plain<<<1, 32, 0, 0>>>();
}
'''
    stub = 'L: static cudaKernel_t k = flash_kernel(&&L); flash_launch<0>'  # each kernel body becomes this
    assert host_only(src) == '''#define DEV(x) __device__ x
template <i32 A, i32 B>
__global__ void __launch_bounds__(256, 2) tk(Pair<i32, f32> p, const f16 *x, i32 n = 4) { STUB(k, &p, &x, &n); }
__device__ __host__ inline i32 both(i32 a) { return a + 1; }
__device__ __forceinline__ f32 dev(f32 a, Pair<i32, i32> q) {}
__device__ f32 table[4];
__global__ void decl(i32 a);
__global__ void plain(void) { STUB(k); }
static void host(f16 *x, i32 n) {
    flash_cfg(dim3(n, 2), 256), tk<1, 2>(Pair<i32, f32>{}, x, n);
    flash_cfg(1, 32, 0, 0), plain();
}
'''.replace('STUB', stub)


@pytest.mark.parametrize('config, backend', STUB_CASES)
def test_stubs(config, backend):  # else the build's first launch of a missing kernel aborts
    lib = build_config(CONFIGS[config], backend)
    assert not missing_kernels(lib._name)
    assert not missing_kernels(make_env(CONFIGS[config]).lib._name)  # the env-only build


def test_stubs_optim():
    flash_dir = frl.flash.cuda.FLASH_DIR
    lib = frl.jit.build([flash_dir/'optim.cuh'], [ENV_DIR/'core.h', flash_dir/'core.h'], {}, 'cuda')
    assert not missing_kernels(str(lib))


def missing_kernels(so):  # the .so's stubs (static k, LAUNCH_H) whose kernel none of its cubins has
    cubins = [c.decode() for c in re.findall(rb'/[^\0]+\.cubin(?=\0)', Path(so).read_bytes())]
    names = []
    nm = subprocess.check_output(['nm', so], text=True)
    for mangled in re.findall(r' _ZZ(\w+)E1k$', nm, flags=re.M):
        extern_c = re.fullmatch(r'(\d+)(\w+)', mangled)  # extern "C" kernels: the bare name
        if extern_c and len(extern_c[2]) == int(extern_c[1]):
            names.append(extern_c[2])
        else:
            names.append(f'_Z{mangled}')
    assert names, f'no stubs in {so}'
    missing = []
    for name in names:
        results = [driver.cuLibraryGetKernel(load_cubin(c), name.encode())[0] for c in cubins]
        if driver.CUresult.CUDA_SUCCESS not in results:
            missing.append(name)
    return missing


def test_struct_offsets(tmp_path):
    cuda = frl.flash.cuda
    fields = [(k, ctypes.c_float) for k in cuda.RUN_CONFIG_KEYS]  # run_configs' row order
    structs = {'Envs': frl.env.base.C_Envs, 'Buffers': cuda.C_Buffers, 'Net': cuda.C_Net,
               'Adam': cuda.C_Adam, 'Muon': cuda.C_Muon, 'Anvil2': cuda.C_Anvil2,
               'RunConfig': type('RunConfig', (ctypes.Structure,), {'_fields_': fields})}
    env = make_env(CONFIGS['cookie'], 64)
    offsets = struct_offsets(env, 'cuda', [cuda.FLASH_DIR/'core.h'], structs, tmp_path/'offsets.cu')
    for name, (c, py) in offsets.items():
        assert py == c, name


def test_gemm_cu():
    proc = subprocess.run([GEMM_BUILD['path']], capture_output=True, text=True)
    out = re.sub(r'\x1b\[[0-9;]*m', '', proc.stdout)  # drop the OK/FAIL colors
    section = None
    sections = set()
    fails = []
    for line in out.splitlines():
        if line.startswith('CORRECTNESS'):
            section = line.split()[1]
        elif m := re.match(r'\s+(.+?)\s+rel_l2=(\S+)\s+max/rms=(\S+)\s+(OK|FAIL)$', line):
            name = re.sub(r'\s+', '_', m[1])  # baseline.txt lines split on whitespace
            METRICS[f'gemm/{section}/{name}/rel_l2'] = float(m[2])
            METRICS[f'gemm/{section}/{name}/max_rms'] = float(m[3])
            sections.add(section)
            if m[4] == 'FAIL':
                fails.append(f'{section}: {line.strip()}')
    assert proc.returncode == 0 and not fails, '\n'.join(fails) or out[-2000:] + proc.stderr
    assert sections == {'gemm', 'chain_fwd', 'chain_bwd'}, 'a section printed no check lines'


def gemm_build():  # nvcc (~11s cold) starts now, its pool job waits for it
    hash_text = ''.join(f.read_text() for f in [GEMM_SRC] + HEADERS) + GEMM_FLAGS
    path = CACHE_DIR/f'test_gemm_{hashlib.sha256(hash_text.encode()).hexdigest()}'
    GEMM_BUILD['path'] = path
    if path.exists() and os.environ.get('JIT') != '1':
        return []
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}_{os.urandom(4).hex()}')  # renamed when done, like jit.build
    proc = subprocess.Popen(f'{nvcc()} {GEMM_FLAGS} -o {tmp} {GEMM_SRC} && mv {tmp} {path}', shell=True)
    return [partial(wait_nvcc, proc)]


def wait_nvcc(proc):
    assert proc.wait() == 0, 'nvcc failed on test_gemm.cu'


@cache
def load_cubin(path):
    err, lib = driver.cuLibraryLoadFromFile(path.encode(), None, None, 0, None, None, 0)
    assert err == driver.CUresult.CUDA_SUCCESS, f'can\'t load {path}'
    return lib
