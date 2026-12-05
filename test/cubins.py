# Builds every kernel family for the archs below, no GPU needed: CI fails if nvcc fails on one (an arch
# guard, static smem). Usage: python test/cubins.py [sm_86 sm_120 ...]
import os
import sys
import subprocess
from concurrent.futures import ThreadPoolExecutor
ARCHS = ('sm_86', 'sm_90', 'sm_120')  # oldest supported (no PDL), PDL with 227 KB smem, RTX 50


def main():
    if 'FLASHRL_ARCH' in os.environ:  # jit.py reads it at import
        return build_all()
    for arch in sys.argv[1:] or ARCHS:
        subprocess.run([sys.executable, __file__], env=os.environ | {'FLASHRL_ARCH': arch}, check=True)


def build_all():
    from common import CONFIGS, STUB_CONFIGS
    cases = [(config, backend) for config in STUB_CONFIGS for backend in CONFIGS[config].backends]
    with ThreadPoolExecutor() as pool:
        list(pool.map(build, *zip(*cases)))
    print(f'{os.environ["FLASHRL_ARCH"]}: {len(cases)} builds ok')


def build(config, backend):  # setup_flash's build, and the env-only one
    import flashrl as frl
    from common import CONFIGS, make_env, make_net
    cfg = CONFIGS[config]
    env = make_env(cfg, device='cpu')
    net = make_net(cfg, backend, env)
    env.device = 'cuda'  # from here on its builds are cuda builds
    frl.flash.cuda.jit_net(env, net, n_steps=cfg.n_steps, use_tiny=backend.endswith('tiny'))
    env.build_lib()


if __name__ == '__main__':
    main()
