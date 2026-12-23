"""Headless, state-stepped robosuite backend. Only info() is agent-facing."""
from __future__ import annotations

import os
import random

# Keep this backend usable on macOS without an interactive OpenGL session or JIT.
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

import numpy as np
import robosuite as suite


class Bench:
    """Panda with normalized OSC_POSE controls at 20 Hz. All distances in meters."""

    def __init__(self, task="lift", seed=0, *, env_factory=None):
        self.env = None
        self._env_factory = env_factory
        self.reset(task, seed)

    def reset(self, task=None, seed=None):
        task = self.task if task is None else task
        seed = self.seed if seed is None else int(seed)
        if task not in ("lift", "stack"):
            raise ValueError("task must be 'lift' or 'stack'")
        if not 0 <= seed < 2**32:
            raise ValueError("seed out of range for NumPy RandomState")

        # robosuite 1.4 draws from the legacy global generators. Re-create the
        # scene to reset gripper targets and XML sampling as well as the physics.
        self.close()
        self.task, self.seed = task, seed
        np_state, py_state = np.random.get_state(), random.getstate()
        try:
            np.random.seed(seed)
            random.seed(seed)
            make_env = self._env_factory or (lambda **kwargs: suite.make(task.capitalize(), **kwargs))
            self.env = make_env(
                robots="Panda",
                controller_configs=suite.load_controller_config(default_controller="OSC_POSE"),
                control_freq=20,
                has_renderer=False,
                has_offscreen_renderer=False,
                use_camera_obs=False,
                ignore_done=True,
            )
            self.obs = self.env.reset()
            for _ in range(8):
                self.obs, self.reward, _, _ = self.env.step([0.0] * 6 + [-1.0])
            self.steps = 0
        except Exception:
            self.close()
            raise
        finally:
            np.random.set_state(np_state)
            random.setstate(py_state)
        return self.info()

    def step(self, action):
        command = np.asarray(action, dtype=float)
        if command.shape != (7,) or not np.isfinite(command).all():
            raise ValueError("expected 7 finite OSC_POSE values")
        self.obs, self.reward, _, _ = self.env.step(command)
        self.steps += 1
        return self.info()

    def info(self):
        left, right = self.obs["robot0_gripper_qpos"]
        return {
            "task": self.task,
            "seed": self.seed,
            "step": self.steps,
            "eef": self.obs["robot0_eef_pos"].tolist(),
            "width": float(abs(left - right)),
            "success": bool(self.env._check_success()),
            "reward": float(self.reward),
        }

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
