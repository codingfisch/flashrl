import os
import re
import math
import torch
import warnings
from pathlib import Path
from inspect import getfile
from functools import cache, cached_property
from ctypes import CDLL, Structure, c_int32, c_int64, c_void_p

from ..jit import build
from ..main import CORE_METRICS
ENV_DIR = Path(__file__).parent.resolve()


class EnvBase:
    ENV_METRICS = ()  # per-agent, in env_step's slot order; NaN when not set (e.g. mid-episode)
    KEY_MAP = {}
    FPS = 10
    PLAY_TIME = None  # play.py's and train.py's seconds of play, None: one whole episode
    TARGET = {}  # {'metric', 'threshold'}: train.py's plot/pbar metric
    CONFIGS = {}  # name -> train.py --config defaults (CLI arg names); first is train.py's default

    def __init__(self, n_agents, n_rows, config_bytes, device=None, use_pixels=False,
                 key_map=None, n_raw_obs=None, pixel_shape=None, disc_acts=None, n_cont_acts=None,
                 n_agents_per_env=None, prev_frame=False, macros=None):
        self.name = re.sub(r'(?<=[a-z])(?=[A-Z])', '_', type(self).__name__).lower()
        self.env_h = Path(getfile(type(self))).resolve().parent / f'{self.name}.h'
        self.device = device or default_device()
        self.config = torch.tensor(bytearray(config_bytes), dtype=torch.uint8, device=self.device)
        self.lib_embed = ()  # embed_key of self.lib's build
        self.n_agents = n_agents
        self.key_map = self.KEY_MAP if key_map is None else key_map
        self.n_rows = n_rows
        self.n_env_metrics = len(self.ENV_METRICS)
        self.metrics = CORE_METRICS + list(self.ENV_METRICS)
        self.n_frames = 2 if prev_frame else 1
        self.pixel_shape = None
        if use_pixels: self.pixel_shape = (self.n_frames * pixel_shape[0], *pixel_shape[1:])
        self.macros = {'N_METRICS': self.n_env_metrics, 'USE_PIXELS': int(use_pixels),
                       'N_RAW_OBS': math.prod(pixel_shape) if use_pixels else n_raw_obs,
                       'N_AGENTS_PER_ENV': n_agents_per_env, 'N_CONT_ACTS': n_cont_acts}
        if use_pixels: self.macros |= dict(zip(['IMG_C', 'IMG_H', 'IMG_W'], pixel_shape))
        if disc_acts is not None:
            if isinstance(disc_acts, int): disc_acts = (disc_acts,)
            disc_acts = [d for d in disc_acts if d]
            assert len(disc_acts) <= MAX_DISC_ACTS, 'too many discrete heads'
            disc_acts += [0] * (MAX_DISC_ACTS - len(disc_acts))
            self.macros |= {f'N_DISC_CHOICES_{i}': d for i, d in enumerate(disc_acts)}
        self.macros = {k: v for k, v in self.macros.items() if v is not None}
        self.macros |= macros or {}
        if prev_frame:  # per-frame sizes as literal macros: gemm's FUSE_L0 #ifs on them
            frame_obs = self.macros.get('N_RAW_OBS')
            frame_obs = frame_obs or self._lib_int('n_raw_obs', self.build_lib(device='cpu'))
            self.macros |= {'N_FRAMES': self.n_frames, 'FRAME_RAW_OBS': frame_obs}
            if use_pixels: self.macros['FRAME_C'] = pixel_shape[0]
        self.cpu_lib = self.build_lib(device='cpu')  # cc build for the constants
        self.n_agents_per_env = self._lib_int('n_agents_per_env')
        assert n_agents % self.n_agents_per_env == 0, f'n_agents % {self.n_agents_per_env} != 0'
        self.n_envs = n_agents // self.n_agents_per_env
        self.n_rands = self._lib_int('n_rands')
        self.n_cont_acts = self._lib_int('n_cont_acts')
        disc_choices = (c_int32 * MAX_DISC_ACTS).in_dll(self.cpu_lib, 'env_disc_choices')
        self.disc_acts = tuple(d for d in disc_choices if d)
        self.n_disc_acts = len(self.disc_acts)
        self.n_output = sum(self.disc_acts) + 2 * self.n_cont_acts + 1
        self.n_act = self.n_cont_acts + self.n_disc_acts
        self.n_raw_obs = self._lib_int('n_raw_obs')
        self.n_obs = self._lib_int('n_obs')
        self.obs_shape = self.pixel_shape if use_pixels else (self.n_obs,)
        self.n_ram_obs_bytes = self._lib_int('n_ram_obs_bytes')
        self.n_ram_bytes = self._lib_int('n_ram_bytes')
        self.ram_stride = -(-self.n_ram_bytes // 128) * 128
        rows = self.obs_rows()
        self.background = None if rows is None else rows.flatten()
        self.ram = torch.zeros(self.n_envs, self.ram_stride, dtype=torch.uint8, device=self.device)
        self.running_return = torch.zeros(n_agents, device=self.device)

    def _lib_int(self, name, lib=None):
        return c_int32.in_dll(lib or self.cpu_lib, f'env_{name}').value

    def build_lib(self, device=None, srcs=(), deps=(), macros=(), cubins=()):
        srcs = [ENV_DIR/'common.h', *srcs]
        deps = [ENV_DIR/'core.h', self.env_h, *deps]
        env_h = os.path.relpath(self.env_h, ENV_DIR)
        defines = {'ENV_H_FILE': f'\\"{env_h}\\"', **self.macros, **dict(macros)}
        lib = CDLL(str(build(srcs, deps, defines, device or self.device, cubins)))
        i, p = c_int32, c_void_p
        lib.run_reset.argtypes          = [C_Envs, p]
        lib.run_step.argtypes           = [C_Envs, p, p, p, p, p, i]
        lib.run_update_returns.argtypes = [i, p, p, p, p, i]
        lib.run_render.argtypes         = [p, p]
        lib.run_get_obs.argtypes        = [C_Envs, p]
        return lib

    def obs_rows(self, macros=None):  # sparse envs: background, then overlay-row deltas (common.h)
        lib = self.build_lib(device='cpu', macros=macros) if macros else self.cpu_lib
        if not hasattr(lib, 'run_get_obs_rows'): return None
        lib.run_get_obs_rows.argtypes = [c_void_p, c_void_p]
        config = self.config.cpu()  # a local keeps the cpu copy alive during the call
        rows = torch.empty(self._lib_int('n_obs_rows', lib), *self.pixel_shape)
        lib.run_get_obs_rows(config.data_ptr(), rows.data_ptr())
        return rows.to(self.device)

    @cache
    def embed_lib(self, macros):
        return self.build_lib(macros=macros)

    @cached_property  # lazy: setup_flash sets its own build first
    def lib(self):
        return self.build_lib()

    def reset(self, rand):
        self.lib.run_reset(c_envs(self), rand.data_ptr())
        self.running_return.zero_()
        return self

    def calc_return(self, bufs):
        self.lib.run_update_returns(self.n_agents,
                                    bufs['reward'].data_ptr(),
                                    bufs['done'].data_ptr(),
                                    self.running_return.data_ptr(),
                                    bufs['metrics'][CORE_METRICS.index('return')].data_ptr(),
                                    bufs['reward'].shape[0])

    def step(self, act, rand, reward, done, metrics):
        self.lib.run_step(c_envs(self),
                          act.data_ptr(),
                          rand.data_ptr(),
                          reward.data_ptr(),
                          done.data_ptr(),
                          metrics.data_ptr(),
                          metrics.stride(0))

    def set_stream(self, stream, embed=None):
        key = embed_key(embed)
        for lib in {self.lib, self.lib if key == self.lib_embed else self.embed_lib(key)}:
            lib.flash_set_stream(c_void_p(stream))

    def obs_tensors(self, embed=None):
        return (None, self.background) if embed is None else (embed.w_embed, embed.background)

    def get_obs(self, obs_ram, out=None, embed=None):
        n = obs_ram.shape[0] * self.n_agents_per_env
        n_obs = self.n_obs if embed is None else embed.n_obs
        obs = torch.empty(n, n_obs, device=self.device) if out is None else out.view(n, n_obs)
        key = embed_key(embed)
        lib = self.lib if key == self.lib_embed else self.embed_lib(key)
        lib.run_get_obs(c_envs(self, embed, obs_ram), obs.data_ptr())
        return obs.view(-1, *self.obs_shape) if embed is None else obs

    def render(self, env_idx=0):
        if os.environ.get('TERM_PROGRAM') == 'Apple_Terminal':
            warnings.warn('Apple Terminal does not support Unicode sextants, so some envs render incorrectly.\n'
                          'For correct rendering use e.g. Ghostty: https://ghostty.org')
        cpu_config = self.config.cpu()  # locals keep the cpu copies alive during the call
        cpu_ram = self.ram[env_idx].cpu()
        self.cpu_lib.run_render(cpu_config.data_ptr(), cpu_ram.data_ptr())


@cache
def default_device():
    archs = [divmod(int(a[3:]), 10) for a in torch.cuda.get_arch_list() if a.startswith('sm_')]
    if torch.cuda.is_available() and archs and torch.cuda.get_device_capability() >= min(archs):
        return 'cuda'
    if Path('/proc/driver/nvidia/version').exists():
        warnings.warn(f'flashrl runs on the CPU: PyTorch {torch.__version__} leaves the GPU unused')
    return 'cpu'


def embed_key(embed):
    return () if embed is None else tuple(embed.macros.items())


def ptr(t):
    return t.data_ptr() if t is not None and t.numel() else None


class C_Envs(Structure):  # common.h's Envs
    _fields_ = [('n_agents', c_int32), ('ram_stride', c_int64)] + \
               [(k, c_void_p) for k in ['config', 'ram', 'w_embed', 'background']]


def c_envs(env, embed=None, ram=None):
    ram = env.ram if ram is None else ram
    return C_Envs(ram.shape[0] * env.n_agents_per_env, ram.stride(0),
                  ptr(env.config), ptr(ram), *map(ptr, env.obs_tensors(embed)))


def h_defines(file, *names):  # an env's #define numbers, for the sizes Python needs before the build
    src = Path(file).with_suffix('.h').read_text()
    return [float(v) if '.' in v else int(v) for v in
            (re.search(rf'#define {n}\s+([\d.]+)', src)[1] for n in names)]


MAX_DISC_ACTS, = h_defines(ENV_DIR/'common.h', 'MAX_DISC_ACTS')
