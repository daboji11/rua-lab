"""Panda redirect. The active target moves exactly once, after a real lift.

Both camera views draw only the active target. The agent must observe the
scene again after pickup. A seed fixes the poses for paired evaluations.
"""
from __future__ import annotations

import cv2
from observer import render
import numpy as np

from camera import detect
from control import LEVELS, Robot as BaseRobot, TARGET_RADIUS_MM as TOLERANCE_MM, target_error_mm


BLUE = (52, 91, 223)


class Robot(BaseRobot):
    def __init__(self, task='redirect', seed=0, on_frame=None):
        if task != 'redirect':
            raise ValueError('expected redirect')
        super().__init__('lift', seed, on_frame)
        self.task = task
        self._changed = False
        self._held_ticks = 0
        self._rest_z = float(self.bench.obs['cube_pos'][2])
        rng = np.random.default_rng(self.seed)
        left = rng.integers([-176, -105], [-133, 106]) / 1000
        right = rng.integers([98, -105], [146, 106]) / 1000
        self._goal, self._next = (left, right) if rng.integers(2) else (right, left)

    def _after_step(self):
        if self._changed:
            return
        env = self.bench.env
        grasped = (self.grip == 'close'
                   and self.bench.obs['cube_pos'][2] >= self._rest_z + .035
                   and env._check_grasp(gripper=env.robots[0].gripper, object_geoms=env.cube))
        self._held_ticks = self._held_ticks + 1 if grasped else 0
        if self._held_ticks >= 2:
            self._goal = self._next
            self._changed = True

    def act(self, cmd, *, valid=None):
        # Observe every physics control tick before notifying a client, even
        # when the client renders only a subset of frames or none at all.
        client = self.on_frame

        def after_tick(robot):
            self._after_step()
            if client is not None:
                client(robot)

        self.on_frame = after_tick
        try:
            return super().act(cmd, valid=valid)
        finally:
            self.on_frame = client

    def snapshot(self):
        state = super().snapshot()
        env = self.bench.env
        pos = self.bench.obs['cube_pos']
        success = (
            self._changed and self.grip == 'open' and state['width'] > .065
            and state['eef'][2] >= .930
            and target_error_mm(pos, self._goal) <= TOLERANCE_MM
            and env.check_contact(env.cube, 'table_collision')
            and np.linalg.norm(env.sim.data.get_joint_qvel(env.cube.joints[0])[:3]) < .005
        )
        # The active target is observable through the cameras only during play.
        state.update(success=bool(success), reward=float(success), tolerance_mm=TOLERANCE_MM)
        if self.done:
            state['stage'] = 'redirected' if self._changed else 'pickup'
            state['error_mm'] = target_error_mm(pos, self._goal)
        return state

    def top(self):
        frame = super().top()
        x, y = np.rint(300 + self._goal * [1000, -1000]).astype(int)
        # The outer circle remains visible around a correctly placed cube.
        cv2.circle(frame, (x, y), 32, BLUE, 3, cv2.LINE_AA)
        cv2.circle(frame, (x, y), TOLERANCE_MM, BLUE, 1, cv2.LINE_AA)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            cv2.line(frame, (x + dx*26, y + dy*26), (x + dx*38, y + dy*38),
                     BLUE, 2, cv2.LINE_AA)
        return frame

    def view(self, camera='main'):
        return render(self.bench.env, self.bench.obs, camera=camera, target=self._goal,
                      radius=TOLERANCE_MM / 1000, outer=.035, color=BLUE)


def _ring(rgb):
    pixels = cv2.findNonZero(cv2.inRange(rgb, BLUE, BLUE))
    if pixels is None:
        raise RuntimeError('no target in overhead view')
    (x, y), _ = cv2.minEnclosingCircle(pixels)
    return round(x), round(y)


def demo_commands(robot, mode='click', *, blind=False):
    """Image-guided reference. blind=True intentionally reuses the initial goal."""
    if mode not in ('click', 'jog'):
        raise ValueError('expected click or jog')

    def goto(target):
        height = isinstance(target, str)
        if mode == 'click':
            yield {'op':target} if height else {'op':'move_xy', 'x':target[0], 'y':target[1]}
            return
        for _ in range(12):
            x, y, z = robot.snapshot()['eef']
            delta = ([0, 0, (LEVELS[target]-z)*1000] if height else
                     [target[0]-300-x*1000, target[1]-300+y*1000, 0])
            if max(abs(v) for v in delta) <= 1.5:
                return
            dx, dy, dz = (round(max(-45, min(45, v))) for v in delta)
            yield {'op':'jog', 'dx':dx, 'dy':dy, 'dz':dz}
        raise RuntimeError('jog target unreachable')

    initial = robot.top()
    initial_goal = _ring(initial)
    red = detect(initial)['red']
    if red is None:
        raise RuntimeError('no red cube in overhead view')
    yield from goto('hover')
    yield from goto((round(300+1000*red[0]), round(300-1000*red[1])))
    yield from goto('pick_z')
    yield {'op':'close'}
    yield from goto('hover')
    goal = initial_goal if blind else _ring(robot.top())
    yield from goto(goal)
    if mode == 'click':
        # The long descent can shift XY. Recenter above the table, before
        # the block touches down, using the same post-grasp observation.
        yield from goto('place_z')
        yield from goto(goal)
    yield from goto('pick_z')
    yield {'op':'open'}
    yield from goto('hover')
    yield {'op':'done'}
