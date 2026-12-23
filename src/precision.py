"""Short-horizon Panda pushing task, built on the MuJoCo Lift scene.

The fingers are closed and held at table height. The overhead image uses
one pixel per millimeter. Success requires actual contact and four quiet
control ticks inside the marked scoring radius. No object positions enter snapshot().
"""
from __future__ import annotations

import cv2
from observer import render
import numpy as np

from control import Robot as BaseRobot, TARGET_RADIUS_MM as RADIUS, target_error_mm

BLUE = (52, 91, 223)
HEIGHT = .818
QUIET_TICKS = 4


class Robot(BaseRobot):
    def __init__(self, task='precision', seed=0, on_frame=None):
        if task != 'precision':
            raise ValueError('expected precision')
        super().__init__('lift', seed)
        self.task = task
        self.grip = 'close'
        try:
            self._prepare()
        except Exception:
            self.close()
            raise
        self.on_frame = on_frame

    def _prepare(self):
        b = self.bench
        env = b.env
        sim = env.sim
        self._joint = env.cube.joints[0]
        # Align the box face to the tool once on reset. Random XY and dimensions
        # come from robosuite. All subsequent motion is contact dynamics.
        q = sim.data.get_joint_qpos(self._joint).copy()
        q[3:] = [1, 0, 0, 0]
        sim.data.set_joint_qpos(self._joint, q)
        sim.forward()
        x, y = q[:2]
        for z, count in ((.970, 30), (HEIGHT, 32)):
            for _ in range(count):
                self._tick([x-.052, y, z], 1.)
        self._start = b.obs['cube_pos'].copy()
        travel = int(np.random.default_rng(self.seed).integers(65, 111))
        self._goal = np.round(self._start[:2]*1000 + [travel, 0])/1000
        self._contact = self._lifted = False
        self._quiet = 0
        b.steps = 0

    def _tick(self, target, limit):
        delta = 15 * (target - self.bench.obs['robot0_eef_pos'])
        self.bench.step([*np.clip(delta, -limit, limit), 0., 0., 0., 1.])

    def _check(self):
        b = self.bench
        env = b.env
        pos = b.obs['cube_pos']
        self._contact |= bool(env.check_contact(env.robots[0].gripper, env.cube))
        self._lifted |= bool(pos[2] > self._start[2]+.004)
        speed = np.linalg.norm(env.sim.data.get_joint_qvel(self._joint)[:3])
        settled = (self._contact and not self._lifted and speed < .004
                   and abs(pos[2]-self._start[2]) < .002
                   and target_error_mm(pos, self._goal) <= RADIUS)
        self._quiet = self._quiet+1 if settled else 0

    def snapshot(self):
        state = super().snapshot()
        success = self._quiet >= QUIET_TICKS
        state.update(success=success, reward=float(success), contact=self._contact,
                     lifted=self._lifted, tolerance_mm=RADIUS)
        if self.done:
            state['error_mm'] = target_error_mm(self.bench.obs['cube_pos'], self._goal)
        return state

    def top(self):
        frame = super().top()
        x, y = np.rint(300 + self._goal*[1000, -1000]).astype(int)
        for radius, thickness in ((28, 2), (RADIUS, 1)):
            cv2.circle(frame, (x, y), radius, BLUE, thickness, cv2.LINE_AA)
        for dx, dy in ((1,0), (-1,0), (0,1), (0,-1)):
            cv2.line(frame, (x+23*dx, y+23*dy), (x+33*dx, y+33*dy), BLUE, 2, cv2.LINE_AA)
        return frame

    def view(self, camera='main'):
        return render(self.bench.env, self.bench.obs, camera=camera, target=self._goal,
                      radius=RADIUS / 1000, outer=.035, color=BLUE)

    def act(self, cmd, *, valid=None):
        if self.done:
            raise RuntimeError('episode already finished')
        if not isinstance(cmd, dict) or type(cmd.get('op')) is not str:
            raise ValueError('expected command with op')
        op = cmd['op']
        eef = self.bench.obs['robot0_eef_pos']
        target = eef.copy()
        target[2] = HEIGHT
        if op == 'move_xy':
            if set(cmd) != {'op','x','y'} or any(type(cmd[k]) is not int or not 0<=cmd[k]<600 for k in ('x','y')):
                raise ValueError('expected integer camera coordinates 0..599')
            target[:2] = [(cmd['x']-300)/1000, (300-cmd['y'])/1000]
        elif op == 'jog':
            delta = [cmd.get(k,0) for k in ('dx','dy','dz')]
            if (set(cmd)-{'op','dx','dy','dz'} or any(type(v) not in (int,float)
                    or not -50<=v<=50 for v in delta) or delta[2]!=0):
                raise ValueError('planar jog only: dx/dy within 50 mm, dz=0')
            target[:2] += np.array(delta[:2])*[.001,-.001]
        elif op not in ('done','wait') or set(cmd) != {'op'}:
            raise ValueError('precision locks Z and grip. Use move_xy, planar jog, wait or done.')
        if valid is not None and not valid():
            raise RuntimeError('action lease expired')
        self.commands += 1
        self.done = op == 'done'
        if self.done:
            return self.snapshot()
        target[:2] = np.clip(target[:2], [-.299,-.299], [.299,.300])
        # Slow strokes keep contact below the tipping threshold. Keep holding
        # after approach, so crossing the circle in flight cannot earn a pass.
        hold = 0
        for i in range(180 if op != 'wait' else 8):
            if valid is not None and not valid():
                raise RuntimeError('action lease expired')
            self._tick(target, .22)
            self._check()
            if self.on_frame is not None:
                self.on_frame(self)
            if np.linalg.norm(self.bench.obs['robot0_eef_pos']-target)<.0015:
                hold += 1
            else:
                hold = 0
            if i>=13 and hold>=12:
                break
        return self.snapshot()


def demo_commands(robot, mode='click'):
    """Read the blue ring from the image. Account for block and finger widths."""
    if mode not in ('click','jog'):
        raise ValueError('expected click or jog')
    pixels = cv2.findNonZero(cv2.inRange(robot.top(), BLUE, BLUE))
    if pixels is None:
        raise RuntimeError('target not visible')
    (x, y), _ = cv2.minEnclosingCircle(pixels)
    x, y = round(x)-30, round(y)
    if mode == 'click':
        yield {'op':'move_xy', 'x':x, 'y':y}
    else:
        for _ in range(5):
            ex, ey, _ = robot.snapshot()['eef']
            dx, dy = round(x-300-ex*1000), round(y-300+ey*1000)
            if max(abs(dx),abs(dy)) <= 1 or robot.snapshot()['success']:
                break
            yield {'op':'jog', 'dx':min(50,max(-50,dx)), 'dy':min(50,max(-50,dy)), 'dz':0}
    yield {'op':'done'}
