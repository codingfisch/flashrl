from .cookie import Cookie
from .selfplay_pong import SelfplayPong
from .cartpole import Cartpole
from .snake import Snake
from .atari_pong import AtariPong
from .atari_breakout import AtariBreakout
from .g2048 import G2048
ENVS = {Env.__name__: Env for Env in [Cookie, SelfplayPong, Cartpole, Snake, AtariPong, AtariBreakout, G2048]}
