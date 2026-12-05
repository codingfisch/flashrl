# cuda headers must follow host_only's rules ("split build magic" below), test_jit.py checks them:
# - signatures hold no { or ; (no `= {}`), kernel params: `type name [= default]`, commas only in one <...>
# - lines with __host__ or #define stay as they are: __host__ __device__ bodies must compile with g++ too
# - launches are k<<<cfg>>>( or k<T, ...><<<cfg>>>(, no nested <> in k's template args
# - every kernel a host function launches must be instantiated in a cubin the build searches
import os
import re
import sys
import torch
import shutil
import hashlib
from pathlib import Path
from functools import cache
from importlib.metadata import version
from subprocess import check_call, Popen

from .main import rollout
CACHE_DIR = Path.home()/'.cache'/'flashrl'
ARCH = os.environ.get('FLASHRL_ARCH', 'native')  # sm_<cc>: builds for that GPU, none needed (CI's cubins.py)
CUDA_FLAGS = f'-arch={ARCH} -use_fast_math'  # -split-compile codegen is nondeterministic


def graph_rollout(env, net, bufs, gamma=.99, lambda_=.95):  # 3-6x faster rollout via CUDA graph
    r, key = bufs['rand_roll'], (id(net), gamma, lambda_)  # frozen by graph
    if bufs.get('graph_key') != key:  # rollout warms up, captures records and runs nothing
        rollout(env, net, bufs, gamma, lambda_)
        stream, embed = torch.cuda.Stream(), getattr(net, 'embed', None)
        bufs['graph'], bufs['graph_key'] = torch.cuda.CUDAGraph(), key
        bufs['graph_rands'] = bufs['act_rand'].clone(), bufs['env_rand'].clone()
        bufs['rand_roll'] = 0  # the graph rolls by 0, replays roll the rands before
        env.set_stream(stream.cuda_stream, embed)
        with torch.cuda.graph(bufs['graph'], stream=stream):
            rollout(env, net, bufs, gamma, lambda_)
        env.set_stream(0, embed)
    else:
        for buf, rands in zip((bufs['act_rand'], bufs['env_rand']), bufs['graph_rands']):
            buf.copy_(rands.roll((r, -r), dims=(0, 1)))
        bufs['graph'].replay()
    bufs['rand_roll'] = r + 1
    return bufs


def build(srcs, deps, macros, device, cubins=()):
    macro_str = ' '.join(f'-D{k}={v}' for k, v in macros.items())
    cc = os.environ.get('CC', 'cc')
    target = cuda_target() if device == 'cuda' else cc
    text = ''.join(f.read_text() for f in deps + srcs + [Path(__file__)])
    text += macro_str + target + str(list(cubins))
    key = hashlib.sha256(text.encode()).hexdigest()
    lib_path = CACHE_DIR/f'{key}.so'
    if lib_path.exists() and os.environ.get('JIT') != '1': return lib_path
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CACHE_DIR/f'{key}_{os.urandom(4).hex()}.so'
    tmp_src = tmp.with_suffix('.cu' if device == 'cuda' else '.c')
    tmp_src.write_text(''.join(f'#include "{f}"\n' for f in srcs))
    if device == 'cuda':
        cubin = lib_path.with_suffix('.cubin')
        build_split(tmp, [cubin, *cubins], tmp_src, srcs, deps, macro_str)
        os.replace(tmp.with_suffix('.cubin'), cubin)  # first: an existing .so implies its .cubin
    else:
        omp = '-fopenmp'
        if sys.platform == 'darwin':  # apple clang lacks -fopenmp: torch's omp.h, bound at load to torch's libomp
            omp = f'-Xpreprocessor -fopenmp -I{Path(torch.__file__).parent}/include -Wl,-undefined,dynamic_lookup'
            omp += ' -framework Accelerate'  # flash/cpu/net.h's sgemm
        flags = f'-shared -O3 -fPIC -march=native -ffast-math -fno-finite-math-only {omp} {macro_str}'
        check_call(f'{cc} {flags} -o {tmp} {tmp_src} -lm', shell=True)
    os.replace(tmp, lib_path)
    if os.environ.get('JIT_SRC') == '1': os.replace(tmp_src, lib_path.with_suffix(tmp_src.suffix))
    else: tmp_src.unlink()
    return lib_path


def build_cubins(src, deps, macro_sets):
    paths, procs = [], []
    text = ''.join(f.read_text() for f in deps + [src, Path(__file__)])
    text += cuda_target()
    for macros in macro_sets:
        macro_str = ' '.join(f'-D{k}={v}' for k, v in macros.items())
        paths.append(path := CACHE_DIR/f'{hashlib.sha256((text + macro_str).encode()).hexdigest()}.cubin')
        if path.exists() and os.environ.get('JIT') != '1': continue
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f'{path.stem}_{os.urandom(4).hex()}.cubin')
        cmd = f'{nvcc()} -cubin -x cu {CUDA_FLAGS} {macro_str} -o {tmp} {src}'
        procs.append((Popen(cmd, shell=True), tmp, path))
    for p, tmp, path in procs:
        if p.wait(): raise RuntimeError(f'nvcc failed on {src}')
        os.replace(tmp, path)
    return paths


def cuda_target():
    return str(torch.cuda.get_device_capability(0)) if ARCH == 'native' else ARCH


@cache
def nvcc():
    if not (path := shutil.which('nvcc')):
        path = next((Path(torch.__file__).parent.parent/'nvidia').glob('cu*/bin/nvcc'), None)
        if path is None:
            raise RuntimeError('nvcc not found: reinstall flashrl (on Linux) or install the CUDA toolkit')
        if torch.version.cuda and not (v := version('nvidia-cuda-nvcc')).startswith(f'{torch.version.cuda}.'):
            raise RuntimeError(f"pip's nvcc {v} does not match torch's CUDA {torch.version.cuda}: "
                               f'install torch from PyPI or the CUDA toolkit {torch.version.cuda}')
    return f'{path} -L{Path(path).resolve().parent.parent/"lib"}'


# --- split build magic starts here (enables faster compilation) ---
# Skips plain nvcc's ~0.5s host pass (cudafe++, cuda_runtime.h): nvcc -cubin compiles device code while
# g++ compiles a host_only() copy: empty __device__ bodies, __global__ bodies launching the cubin kernel
# of the same mangled name (dladdr, LAUNCH_H), and k<<<cfg>>>(args) as flash_cfg(cfg), k(args).
# Stubs search the build's cubin, then build_lib()'s cubins (build_cubins: macro-free kernels like gemm_kernel).
# -fno-gnu-unique: else template statics (cached kernels, smem opt-ins) are shared across loaded builds.

def build_split(out, cubins, cu, srcs, deps, macro_str):  # out: the .so, its .cubin next to it
    host = out.with_name(f'{out.stem}_host')
    for f in set(deps + srcs):
        h = host/f.relative_to(f.anchor)
        h.parent.mkdir(parents=True, exist_ok=True)
        h.write_text(host_only(f.read_text()))
    paths = ', '.join(f'"{c}"' for c in cubins)
    (host/'launch.h').write_text(f'static const char *flash_cubins[] = {{{paths}}};' + LAUNCH_H)
    (host/'host.cpp').write_text(''.join(f'#include "{f.relative_to(f.anchor)}"\n' for f in srcs))
    device_cmd = f'{nvcc()} -cubin {CUDA_FLAGS} {macro_str} -o {out.with_suffix(".cubin")} {cu}'
    host_cmd = (f'{nvcc()} -shared -Xcompiler -fPIC,-w,-fno-gnu-unique -Xlinker -Bsymbolic -x c++ '
                f'-D__CUDACC__ -include {host/"launch.h"} {macro_str} -o {out} {host/"host.cpp"}')
    procs = [Popen(cmd, shell=True) for cmd in (device_cmd, host_cmd)]
    if any([p.wait() for p in procs]): raise RuntimeError(f'nvcc failed, see {host}')
    shutil.rmtree(host)


def host_only(src):
    out, pos = [], 0
    for m in re.finditer(r'\b__(global|device)__\b', src):
        if m.start() < pos: continue
        body, depth = m.end(), 0
        while src[body] not in '{;' or depth:
            depth += {'(': 1, ')': -1}.get(src[body], 0)
            body += 1
        decl, sig = src[m.end():body], src[src.rfind('\n', 0, m.start()) + 1:body]
        if src[body] == ';' or ')' not in decl: continue
        if '__host__' in sig or '#define' in sig: continue
        new_body = '{}'
        if m.group(1) == 'global':
            close = decl.rindex(')')
            inner = decl[decl.rindex('(', 0, close) + 1:close]
            params = [a for a in re.split(r',(?![^<]*>)', inner) if a.strip() not in ('', 'void')]
            names = [re.findall(r'\w+', a.split('=')[0])[-1] for a in params]
            args = ''.join(f', &{n}' for n in names)
            pdl = int('PDL_WAIT()' in src[body:block_end(src, body)])
            new_body = f'{{ L: static cudaKernel_t k = flash_kernel(&&L); flash_launch<{pdl}>(k{args}); }}'
        out += [src[pos:body], new_body]
        pos = block_end(src, body)
    src = ''.join(out) + src[pos:]
    launch = r'(\w+(?:<[^<>;]*>)?)\s*<<<(.*?)>>>\s*\('
    return re.sub(launch, r'flash_cfg(\2), \1(', src, flags=re.S)


def block_end(src, i):
    depth = 0
    for m in re.compile(r'[{}]').finditer(src, i):
        depth += 1 if m[0] == '{' else -1
        if depth == 0: return m.end()


LAUNCH_H = r'''
#define __CUDA_FP16_H__  // cuda_fp16.h's include guard: core.h gets the stub half below
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#undef __launch_bounds__
#define __launch_bounds__(...)

struct __half { uint16_t x; };
typedef __half half;

static void flash_check(cudaError_t err, const char *what, const char *name) {
    if (err) {
        fprintf(stderr, "flashrl: %s %s\n", what, name);
        abort();
    }
}

static const int flash_n_cubins = sizeof flash_cubins / sizeof *flash_cubins;

static cudaKernel_t flash_kernel(void *addr) {  // addr: in the host stub of the kernel's mangled name
    static cudaLibrary_t libs[flash_n_cubins];  // loaded on first search
    Dl_info info;
    cudaKernel_t k;
    dladdr(addr, &info);
    for (int i = 0; i < flash_n_cubins; i++) {
        const char *path = flash_cubins[i];
        if (!libs[i]) {
            cudaError_t err = cudaLibraryLoadFromFile(&libs[i], path, 0, 0, 0, 0, 0, 0);
            flash_check(err, "can't load", path);
        }
        if (cudaLibraryGetKernel(&k, libs[i], info.dli_sname) == cudaSuccess) return k;
        cudaGetLastError();  // a later cubin may have it: don't leave the miss for the next error check
    }
    flash_check(cudaErrorSymbolNotFound, "no kernel", info.dli_sname);
    return k;
}

struct FlashCfg { dim3 g, b; size_t smem; cudaStream_t st; };
static thread_local FlashCfg flash_next;
static cudaStream_t flash_stream;  // graph capture: launches without a stream go to the capture stream
extern "C" void flash_set_stream(cudaStream_t st) { flash_stream = st; }
static void flash_cfg(dim3 g, dim3 b, size_t smem = 0, cudaStream_t st = flash_stream) {
    flash_next = {g, b, smem, st};
}
template <int PDL, class... P> static void flash_launch(cudaKernel_t k, P *...params) {
    void *args[] = {(void *)params..., 0};  // 0: C++ has no empty arrays
    cudaLaunchAttribute pdl = {cudaLaunchAttributeProgrammaticStreamSerialization};
    pdl.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {flash_next.g, flash_next.b, flash_next.smem, flash_next.st, &pdl, PDL};
    cudaLaunchKernelExC(&cfg, (const void *)k, args);
}

template <class... P> cudaError_t cudaFuncSetAttribute(void (*f)(P...), cudaFuncAttribute attr, int value) {
    return cudaFuncSetAttribute((const void *)flash_kernel((void *)f), attr, value);
}
template <class A, class B> static inline auto min(A a, B b) { return a < b ? a : b; }
template <class A, class B> static inline auto max(A a, B b) { return a > b ? a : b; }
'''
