"""Backward-compatible import path for the Gymnasium env.

The environment now lives in the installable ``waremax_gym`` package::

    from waremax_gym import WaremaxAllocEnv
"""

from waremax_gym.env import WaremaxAllocEnv, make_env

__all__ = ["WaremaxAllocEnv", "make_env"]
