"""Panda simulation commands in table coordinates and millimeters."""
from __future__ import annotations

import math
import cv2
import numpy as np

from bench import Bench
from camera import detect, overhead
from observer import render

TASKS = ('lift', 'stack', 'move_left', 'line_up')
LEVELS = {'hover': .990, 'pick_z': .828, 'place_z': .880}
TARGET_RADIUS_MM = 12
STACK_MIN_REACH_MM = 100


def target_error_mm(pos, goal):
    # Distance in the tabletop plane. Round away floating-point noise at
    # the inclusive boundary without rounding to the displayed precision.
    return round(math.dist(pos[:2], goal) * 1000, 9)


class Robot:
    def __init__(self, task='stack', seed=0, on_frame=None):
        if task not in TASKS:
            raise ValueError(f'unknown task {task}')
        self.bench = Bench('stack' if task in ('stack', 'line_up') else 'lift', seed)
        self.task = task
        self.seed = self.bench.seed
        self.on_frame = on_frame
        self.commands = 0
        self.grip = 'open'
        self.done = False
        if task == 'stack':
            self._space_stack_start()

    def _space_stack_start(self):
        """Keep the sampled layout unless a straight descent starts too near red."""
        b = self.bench
        hand = b.obs['robot0_eef_pos'][:2]
        if target_error_mm(b.obs['cubeA_pos'], hand) >= STACK_MIN_REACH_MM:
            return
        # At reset only, keep height and yaw and place red on the opposite
        # side of the tool from green in Y, with at least 80 mm clearance.
        dx, dy = np.random.default_rng(self.seed).integers([105, 80], [126, 101]) / 1000
        joint = b.env.cubeA.joints[0]
        sim = b.env.sim
        pose = sim.data.get_joint_qpos(joint).copy()
        pose[:2] = hand + [dx, -dy if b.obs['cubeB_pos'][1] >= hand[1] else dy]
        sim.data.set_joint_qpos(joint, pose)
        sim.forward()
        b.obs = b.env._get_observations(force_update=True)

    def _target(self):
        if self.task == 'move_left':
            return np.array([-.130, 0.])
        if self.task == 'line_up':
            return self.bench.obs['cubeB_pos'][:2] - [.110, 0]
        return None

    def top(self):
        rgb = overhead(self.bench.env, self.bench.obs)
        goal = self._target()
        if goal is not None:
            p = tuple(np.rint(goal * [1000,-1000] + 300).astype(int))
            cv2.circle(rgb, p, 28, (77, 96, 220), 2, cv2.LINE_AA)
        return rgb

    def view(self, camera='main'):
        return render(self.bench.env, self.bench.obs, camera=camera,
                      target=self._target(), radius=.028, outer=0)

    def snapshot(self):
        state = self.bench.info()
        state.update(task=self.task, grip=self.grip, commands=self.commands, done=self.done)
        goal = self._target()
        if goal is not None:
            pos = self.bench.obs['cubeA_pos' if self.task == 'line_up' else 'cube_pos']
            success = (np.linalg.norm(pos[:2]-goal) <= .028 and abs(pos[2]-.820) < .005
                       and state['eef'][2] >= .93 and state['width'] > .065
                       and self.grip == 'open')
            state.update(success=bool(success), reward=float(success))
        return state

    def close(self):
        self.bench.close()

    def act(self, cmd, *, valid=None):
        if self.done:
            raise RuntimeError("episode already finished")
        if not isinstance(cmd, dict) or type(cmd.get('op')) is not str:
            raise ValueError('expected command with op')
        op = cmd['op']
        target = np.array(self.bench.info()['eef'])
        grip = self.grip
        if op == 'move_xy':
            if set(cmd) != {'op','x','y'} or any(type(cmd[k]) is not int or not 0 <= cmd[k] < 600 for k in ('x','y')):
                raise ValueError("expected original integer camera coordinates 0..599")
            target[:2] = [(cmd['x'] - 300)/1000, (300 - cmd['y'])/1000]
            steps = 24
        elif op == 'jog':
            delta = [cmd.get(k,0) for k in ('dx','dy','dz')]
            if set(cmd)-{'op','dx','dy','dz'} or any(type(v) not in (int,float) or not -50 <= v <= 50 for v in delta):
                raise ValueError('expected millimeter jog deltas within ±50')
            target += np.array(delta) * [.001,-.001,.001]
            steps = 14
        elif set(cmd) != {'op'}:
            raise ValueError('unexpected command arguments')
        elif op in LEVELS:
            target[2] = LEVELS[op]
            steps = 30 if op == 'hover' else 20
        elif op in ('up','down'):
            target[2] += .02 if op == 'up' else -.02
            steps = 14
        elif op in ('open','close'):
            grip = op
            steps = 15
        elif op == 'wait':
            steps = 8
        elif op == 'done':
            steps = 0
        else:
            raise ValueError(f'unknown command {op}')
        if valid is not None and not valid():
            raise RuntimeError('action lease expired')
        self.commands += 1
        self.done = op == 'done'
        self.grip = grip
        target = np.clip(target, [-.299,-.299,.824], [.299,.300,1.12])
        for _ in range(steps):
            if valid is not None and not valid():
                raise RuntimeError('action lease expired')
            d = np.clip(15 * (target - self.bench.obs['robot0_eef_pos']), -1, 1)
            self.bench.step([*d, 0., 0., 0., 1. if grip == 'close' else -1.])
            if self.on_frame is not None:
                self.on_frame(self)
        return self.snapshot()


def demo_commands(robot, mode='click'):
    """Feedback controller. Its inputs are the overhead image and proprioception."""
    if mode not in ('click', 'jog'):
        raise ValueError('expected click or jog')

    def xy(name):
        pos = detect(robot.top())[name]
        if pos is None:
            raise RuntimeError(f'{name} block not visible')
        return round(300 + 1000*pos[0]), round(300 - 1000*pos[1])

    def goto(pixel=None, level=None):
        if mode == 'click':
            if level:
                yield {'op':level}
            else:
                yield {'op':'move_xy', 'x':pixel[0], 'y':pixel[1]}
            return
        for _ in range(12):
            x,y,z = robot.snapshot()['eef']
            if level:
                delta = [0,0,1000*(LEVELS[level]-z)]
            else:
                delta = [pixel[0]-300-x*1000, pixel[1]-300+y*1000, 0]
            if max(abs(i) for i in delta) <= 1.5:
                return
            dx,dy,dz = [round(max(-45,min(45,i))) for i in delta]
            yield {'op':'jog', 'dx':dx, 'dy':dy, 'dz':dz}
        raise RuntimeError("jog target unreachable")

    yield from goto(level='hover')
    yield from goto(pixel=xy('red'))
    yield from goto(level='pick_z')
    yield {'op':'close'}
    yield from goto(level='hover')
    if robot.task != 'lift':
        if robot.task == 'move_left':
            goal = (170,300)
        else:
            gx,gy = xy('green')
            goal = (gx-110,gy) if robot.task == 'line_up' else (gx,gy)
        yield from goto(pixel=goal)
        yield from goto(level='place_z' if robot.task=='stack' else 'pick_z')
        yield {'op':'open'}
        yield from goto(level='hover')
    yield {'op':'done'}
