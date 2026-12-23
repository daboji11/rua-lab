"""Offline smoke tests. Synthetic labels and scores live only in a temporary folder."""
import csv
import json
import time
from tempfile import TemporaryDirectory
from pathlib import Path

import cv2
import numpy as np
from server import Session
from scorecard import render
import control, door_task, observer, redirect_task, precision

def check_views(session):
    images = session.current[1]
    def decode(name):
        return cv2.imdecode(np.frombuffer(images['/'+name+'.jpg'], np.uint8), cv2.IMREAD_COLOR)
    main, side, pair = map(decode, ('view', 'side', 'pair'))
    assert main.shape == side.shape == (600, 800, 3)
    assert pair.shape == (600, 1600, 3) and not np.array_equal(main, side)
    for half, frame in zip(np.hsplit(pair, 2), (main, side)):
        # JPEG chroma interpolation can change pixels at the join.
        assert np.array_equal(half[:, 8:-8], frame[:, 8:-8])

def check_marker(robot, covered):
    for camera in ('main', 'side'):
        bench = robot.bench
        plain = observer.render(bench.env, bench.obs, camera=camera)
        inner = observer.render(bench.env, bench.obs, camera=camera,
                                target=robot._goal, radius=precision.RADIUS/1000, outer=0)
        # The inner ring disappears under the block. Some of the outer
        # guide remains visible on the tabletop in both cameras.
        assert np.array_equal(plain, inner) == covered, camera
        assert not np.array_equal(plain, robot.view(camera)), camera

def as_python(cmd):
    values = ', '.join(f'{k}={v!r}' for k,v in cmd.items() if k!='op')
    return f"robot.{cmd['op']}({values})"

def check_joystick_rejects_xy(session):
    before = session.state()
    robot_before = session.bot.snapshot()
    assert before['started'] and before['mode']=='joystick'
    try:
        session.post('/act', {'op':'move_xy', 'x':400, 'y':300})
    except ValueError:
        pass
    else:
        raise AssertionError('joystick accepted absolute XY')
    after = session.state()
    robot_after = session.bot.snapshot()
    assert after['robot_commands']==before['robot_commands']==len(session.history)
    for key in ('commands', 'step', 'eef'):
        assert after[key]==before[key], f'joystick rejection changed {key}'
        assert robot_after[key]==robot_before[key], f'robot changed {key} after rejection'

def check_push_limits():
    assert precision.RADIUS == redirect_task.TOLERANCE_MM == 12
    assert control.target_error_mm([.143, .001, .821], [.131, .001]) == 12
    assert control.target_error_mm([.141, .011, .821], [.131, .001]) > 12
    # Two real contacts on either side of the radius, no score writes.
    for x, expected in ((410, True), (414, False)):
        bot = precision.Robot(seed=0)
        try:
            bot.act(dict(op='move_xy', x=x, y=299))
            live = bot.act(dict(op='wait'))
            assert live['contact'] and not live['lifted'] and 'error_mm' not in live
            result = bot.act(dict(op='done'))
            print('push', round(result['error_mm'], 3), 'mm', result['success'], flush=True)
            assert (result['error_mm'] <= 12) == result['success'] == expected
        finally:
            bot.close()

def check_stack_reach():
    for seed in (0, 1):
        bot = control.Robot('stack', seed)
        try:
            obs = bot.bench.obs
            start = obs['cubeA_pos'].copy()
            assert control.target_error_mm(start, obs['robot0_eef_pos'][:2]) >= 100
            assert control.target_error_mm(start, obs['cubeB_pos'][:2]) >= 80
            for op in ('pick_z', 'close', 'hover'):
                bot.act({'op':op})
            assert abs(bot.bench.obs['cubeA_pos'][2] - start[2]) < .002
        finally:
            bot.close()

def check():
    check_push_limits()
    check_stack_reach()
    tasks={'precision':precision, 'door':door_task, 'redirect':redirect_task, 'stack':control}
    with TemporaryDirectory() as tmp:
        session=Session(tmp)
        try:
            folder=Path(tmp)
            check_joystick_rejects_xy(session)  # default sandbox
            session.post('/act',{'op':'wait'})
            session.post('/finish',{})
            session.reset('precision','astra','code',0)
            assert not list(folder.iterdir()), 'sandbox or unrevealed task was recorded'
            first=session.post('/start',{})
            aborted=folder/'episodes'/first['autosave']['run_id']
            session.post('/code',{'code':'robot.wait()'})
            partial=json.loads((aborted/'run.json').read_text())
            assert partial['status']=='in_progress' and partial['commands']==[{'op':'wait'}]
            session.reset('precision','astra','code',0)
            partial=json.loads((aborted/'run.json').read_text())
            assert partial['status']=='aborted' and (aborted/partial['replay']).is_file()
            assert not (folder/'runs.jsonl').exists()
            assert 'panel' not in session.state()['tasks']
            try:
                session.reset('panel','sandbox','joystick')
            except ValueError:
                pass
            else:
                raise AssertionError('removed task still reachable')
            for task,controller in tasks.items():
                for mode in ('code','joystick'):
                    pre=session.reset(task,'skydive',mode,0)
                    assert not pre['started'] and not pre['goal'] and 'seed' not in pre and 'task' not in pre
                    for path,body in [('/act',{'op':'wait'}),('/code',{'code':'robot.wait()'}),('/finish',{})]:
                        try:
                            session.post(path,body)
                        except ValueError:
                            continue
                        raise AssertionError('accepted an early action')
                    state=session.post('/start',{})
                    if task in ('precision','redirect'):
                        assert 'error_mm' not in state and state['tolerance_mm']==12
                        assert '12 mm' in state['goal']
                    check_views(session)
                    if task=='precision' and mode=='code':
                        check_marker(session.bot, False)
                    time.sleep(.03)
                    assert session.state()['seconds']>=.02
                    if mode=='joystick':
                        check_joystick_rejects_xy(session)
                    if task=='door':
                        assert 'angle_deg' not in session.state() and not session.state()['success']
                        if mode == 'joystick':
                            idle = session.post('/act', {'op':'wait'})
                        else:
                            idle = session.post('/code', {'code':'robot.wait()'})
                        assert not idle['success']
                    # The offline fixture can read the internal sensor directly.
                    seq=controller.demo_commands(session.bot,'jog' if mode=='joystick' else 'click')
                    if mode=='code' and task=='redirect':
                        # The lift moves the ring. The following wait must still execute.
                        first=[as_python(next(seq)) for _ in range(5)]+['robot.wait()']
                        r=session.post('/code',{'code':'\n'.join(first)})
                        assert session.bot._changed and r['robot_commands']==6 and r['grip']=='close'
                        assert session.history[-1]=={'op':'wait'} and r['goal']==state['goal']
                        assert 'stage' not in r and 'changed' not in r
                        rest=[as_python(c) for c in seq if c['op']!='done']
                        session.post('/code',{'code':'\n'.join(rest)})
                    else:
                        for c in seq:
                            if c['op']=='done': break
                            if mode=='code':
                                session.post('/code',{'code':as_python(c)})
                            else:
                                session.post('/act',c)
                    if task=='redirect':
                        live=session.state()
                        assert session.bot._changed and live['goal']==state['goal']
                        assert all(k not in s for s in (state, live) for k in ('stage','changed'))
                    ops = [cmd['op'] for cmd in session.history]
                    if mode=='code':
                        assert 'move_xy' in ops, '/code did not execute move_xy'
                    else:
                        assert 'jog' in ops and 'move_xy' not in ops
                    if task in ('precision','redirect'):
                        assert 'error_mm' not in session.state() and '12 mm' in session.state()['goal']
                    r=session.post('/finish',{})
                    if task in ('precision','redirect'):
                        assert 0 <= r['error_mm'] <= r['tolerance_mm'] == 12
                    check_views(session)
                    saved=r['autosave']
                    assert saved['status']=='saved' and saved['replay']=='ready'
                    episode=folder/'episodes'/saved['run_id']
                    data=json.loads((episode/'run.json').read_text())
                    assert data['status']=='finished' and data['commands']==session.history
                    assert len(data['command_seconds'])==len(session.history)
                    assert data['seconds']==r['seconds'] and data['calls'] is None
                    assert (episode/saved['video']).stat().st_size>0
                    assert data['frame_count']==len(list((episode/'frames').glob('*.jpg')))
                    if task=='precision' and mode=='code':
                        check_marker(session.bot, True)
                    if task=='door':
                        assert r['angle_deg']>=r['target_deg'] and r['stable']
                    print(task,mode,r['success'],r['robot_commands'],flush=True)
                    assert r['success'] and r['calls'] is None and r['seconds']>0
            rows=[json.loads(s) for s in (Path(tmp)/'runs.jsonl').read_text().splitlines()]
            assert len(rows)==8 and render(rows, tasks).count('调用不可见')>=8
            assert (folder/'scorecard.md').is_file()
            with (folder/'results.csv').open() as f:
                csv_rows=list(csv.DictReader(f))
            assert len(csv_rows)==8 and all(r['calls']=='' for r in csv_rows)
        finally:
            session.close()

if __name__=='__main__':
    check()
