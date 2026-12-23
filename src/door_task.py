"""A passive MuJoCo gate. Push with closed fingers, then back away.

The joint has inertia, friction and damping. Nothing writes its position
or velocity after reset. The green floor stripe is a non-colliding marker.
"""
from __future__ import annotations

import math
from xml.etree import ElementTree as ET

import cv2
import numpy as np

from bench import Bench
from control import Robot as BaseRobot
from robosuite.environments.manipulation.lift import Lift


HINGE = np.array([-.060, -.095])
TARGET_DEG = 70.
Z = .894
LEAF = ('door_panel_collision', 'door_tip_collision')


def _vec(values):
    return ' '.join(str(float(x)) for x in values)


def _box(body, name, pos, size, color, *, collision=False, **extra):
    mask = '1' if collision else '0'
    ET.SubElement(body, 'geom', type='box', name=name, pos=_vec(pos), size=_vec(size),
                  rgba=_vec((*color, 1)), group='0' if collision else '1',
                  contype=mask, conaffinity=mask, **extra)


class SwingGate(Lift):
    def _load_model(self):
        super()._load_model()
        world = self.model.worldbody
        # The stock Lift scene supplies Panda, its controller and the table.
        # Keep its unused free object out of the workspace and observer.
        for geom in world.iter('geom'):
            if geom.get('name', '').startswith('cube'):
                geom.set('group', '0')
        fixture = ET.SubElement(world, 'body', name='gate_mount', pos=_vec((*HINGE, .800)))
        grey = (.16, .2, .25)
        _box(fixture, 'door_post', [0, 0, .060], [.010, .010, .060], grey)
        _box(fixture, 'door_post_collision', [0, 0, .060], [.010, .010, .060], grey, collision=True)
        _box(fixture, 'door_base', [0, 0, .002], [.021, .021, .002], grey)
        angle = math.radians(TARGET_DEG)
        _box(fixture, 'door_goal', [.100*math.cos(angle), .100*math.sin(angle), .0015],
             [.090, .011, .0015], (.06, .72, .38), quat=_vec([math.cos(angle/2), 0, 0, math.sin(angle/2)]))
        leaf = ET.SubElement(fixture, 'body', name='gate_leaf')
        ET.SubElement(leaf, 'joint', name='door_hinge', type='hinge', axis='0 0 1',
                      limited='true', range='0 1.57079633', damping='.065', frictionloss='.018',
                      armature='.0003')
        for name, lo, hi, color in [('door_panel', .012, .100, (.10, .28, .52)),
                                    ('door_tip', .100, .155, (.99, .68, .09))]:
            p = [(lo+hi)/2, 0, .055]
            half = [(hi-lo)/2, .007, .050]
            _box(leaf, name, p, half, color, mass='0')
            _box(leaf, name+'_collision', p, half, color, collision=True,
                 density='780', friction='.35 .003 .0001')

    def _reset_internal(self):
        super()._reset_internal()
        joint = self.cube.joints[0]
        q = self.sim.data.get_joint_qpos(joint).copy()
        q[:2] = [.34, -.34]
        self.sim.data.set_joint_qpos(joint, q)
        self.sim.forward()

    def _check_success(self):
        return float(self.sim.data.get_joint_qpos('door_hinge')) >= math.radians(TARGET_DEG)


class Robot(BaseRobot):
    def __init__(self, task='door', seed=0, on_frame=None):
        if task != 'door':
            raise ValueError('expected door')
        self.bench = Bench('lift', seed, env_factory=SwingGate)
        self.task = task
        self.seed = self.bench.seed
        self.on_frame = None
        self.commands = 0
        self.grip = 'close'
        self.done = False
        self._pushed = False
        self._quiet = 0
        try:
            for z, count in ((.990, 32), (Z, 30)):
                for _ in range(count):
                    self._tick([.055, -.140, z], 1.)
            self.bench.steps = 0
        except Exception:
            self.close()
            raise
        self.on_frame = on_frame

    def _tick(self, target, speed):
        d = np.clip(15*(target - self.bench.obs['robot0_eef_pos']), -speed, speed)
        self.bench.step([*d, 0., 0., 0., 1.])

    def _angle(self):
        return math.degrees(float(self.bench.env.sim.data.get_joint_qpos('door_hinge')))

    def _contact(self, geoms=LEAF):
        env = self.bench.env
        return bool(env.check_contact(env.robots[0].gripper, list(geoms)))

    def _check(self):
        self._pushed |= self._contact(('door_tip_collision',))
        velocity = self.bench.env.sim.data.get_joint_qvel('door_hinge')
        # Require a visible retreat, not an intermittent loss of contact
        # between solver ticks. Distance is measured to the finite leaf.
        theta = math.radians(self._angle())
        axis = np.array([math.cos(theta), math.sin(theta)])
        wrist = self.bench.obs['robot0_eef_pos'][:2] - HINGE
        gap = np.linalg.norm(wrist - np.clip(wrist @ axis, .012, .155)*axis)
        clear = gap >= .045 and not self._contact() and abs(math.degrees(float(velocity))) < 2.
        self._quiet = self._quiet + 1 if clear else 0

    def snapshot(self):
        state = super().snapshot()
        angle = self._angle()
        stable = self._quiet >= 4
        success = self._pushed and angle >= TARGET_DEG and stable
        state.update(angle_deg=round(angle, 2), target_deg=TARGET_DEG, contact=self._contact(),
                     stable=stable, success=success, reward=float(success))
        return state

    def top(self):
        # Offline overhead fixture. The public observer uses the 3D mesh.
        frame = super().top()
        def pixel(p):
            return tuple(np.rint(300 + p*[1000, -1000]).astype(int))
        anchor = pixel(HINGE)
        theta = math.radians(TARGET_DEG)
        direction = np.array([math.cos(theta), math.sin(theta)])
        cv2.line(frame, anchor, pixel(HINGE + .190*direction), (18, 177, 107), 20, cv2.LINE_AA)
        theta = math.radians(self._angle())
        direction = np.array([math.cos(theta), math.sin(theta)])
        mid = pixel(HINGE + .100*direction)
        cv2.line(frame, anchor, mid, (36, 68, 122), 14, cv2.LINE_AA)
        cv2.line(frame, mid, pixel(HINGE + .155*direction), (249, 187, 33), 14, cv2.LINE_AA)
        cv2.circle(frame, anchor, 11, (64, 68, 74), -1, cv2.LINE_AA)
        return frame

    def act(self, cmd, *, valid=None):
        if self.done:
            raise RuntimeError('episode already finished')
        if not isinstance(cmd, dict) or type(cmd.get('op')) is not str:
            raise ValueError('expected command with op')
        op = cmd['op']
        target = self.bench.obs['robot0_eef_pos'].copy()
        target[2] = Z
        if op == 'move_xy':
            if set(cmd) != {'op', 'x', 'y'} or any(type(cmd[k]) is not int or not 0<=cmd[k]<600 for k in ('x','y')):
                raise ValueError('expected integer workspace coordinates 0..599')
            target[:2] = [(cmd['x']-300)/1000, (300-cmd['y'])/1000]
        elif op == 'jog':
            delta = [cmd.get(k, 0) for k in ('dx', 'dy', 'dz')]
            if (set(cmd)-{'op','dx','dy','dz'} or any(type(v) not in (int, float)
                    or not -50<=v<=50 for v in delta) or delta[2]!=0):
                raise ValueError('planar jog only: dx/dy within 50 mm, dz=0')
            target[:2] += np.array(delta[:2])*[.001,-.001]
        elif op not in ('wait', 'done') or set(cmd) != {'op'}:
            raise ValueError('door locks Z and grip. Use move_xy, planar jog, wait or done.')
        if valid is not None and not valid():
            raise RuntimeError('action lease expired')
        self.commands += 1
        self.done = op == 'done'
        if self.done:
            return self.snapshot()
        target[:2] = np.clip(target[:2], [-.299, -.299], [.299, .300])
        hold = 0
        for _ in range(8 if op == 'wait' else 100):
            if valid is not None and not valid():
                raise RuntimeError('action lease expired')
            self._tick(target, .29)
            self._check()
            if self.on_frame is not None:
                self.on_frame(self)
            hold = hold+1 if np.linalg.norm(self.bench.obs['robot0_eef_pos']-target) < .005 else 0
            if hold >= 8:
                break
        return self.snapshot()


def demo_commands(robot, mode='click'):
    if mode=='click':
        for x,y in [(355, 290), (255, 290), (305, 290)]:
            yield {'op':'move_xy','x':x,'y':y}
    elif mode=='jog':
        for x,y in [(0,-50)]*3 + [(-50,0)]*2 + [(50,0)]:
            yield {'op':'jog','dx':x,'dy':y,'dz':0}
    else:
        raise ValueError('expected click or jog')
    yield {'op':'done'}
