"""Offline tests for the Python driver. All simulator runs and scores are temporary."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
import threading
import time
from urllib.request import urlopen

from client import Client
from python_server import Session, Handler
from python_runtime import execute


# The final XY move is a seed-0 test fixture. This program never uses the
# simulator's private object coordinates, renderer, or the overhead test view.
VISION_PROGRAM = """
def red_pixels(rgb):
    mask = cv2.inRange(rgb, (150, 0, 0), (255, 120, 120))
    return np.count_nonzero(mask)

main = robot.image('main')
side = robot.image('side')
pair = robot.image('pair')
print(main.shape, side.shape, pair.shape, main.dtype)
probe_step = int(math.sqrt(25))
for i in range(2):
    live = robot.state()
    if live['grip'] == 'close' and live['robot_commands'] == i and live['xyz_mm'][0] < 0:
        if red_pixels(robot.image('side')) > 500 and red_pixels(main) > 300:
            robot.jog(probe_step, 0, 0)
if np.count_nonzero(robot.image('side') != side) > 0:
    robot.move_xy(410, 299)
    robot.wait()
print('finished', robot.state()['robot_commands'], robot.state()['success'])
"""


def run(session, source, *, error=False):
    result = session.post('/python', {'code': source})
    assert result['python'] is True
    assert result['python_error'] is error, (source, result['output'])
    assert not result['python_busy']
    if error:
        assert result['output'].strip(), 'missing error in console'
    return result


def reject_execution(session):
    """Requests before reveal, after finish, and in Joystick must not run."""
    before = session.state()
    try:
        result = session.post('/python', {'code': 'robot.wait()'})
    except (ValueError, RuntimeError):
        pass
    else:
        assert result.get('python_error'), 'unexpected Python access'
    after = session.state()
    for key in ('started', 'done', 'robot_commands', 'eef'):
        assert before[key] == after[key], key


def check_scored(session, folder, driver):
    session.reset('precision', driver, 'code', 0)
    reject_execution(session)
    start = session.post('/start', {})
    assert 'task' in start and start['robot_commands'] == 0
    episode = folder / 'episodes' / start['autosave']['run_id']
    live = run(session, VISION_PROGRAM)
    assert '(600, 800, 3) (600, 800, 3) (600, 1600, 3) uint8' in live['output'], live['output']
    assert 'finished 4 True' in live['output'], live['output']
    assert [c['op'] for c in session.history] == ['jog', 'jog', 'move_xy', 'wait']
    partial = json.loads((episode / 'run.json').read_text())
    assert partial['status'] == 'in_progress' and partial['commands'] == session.history
    assert len(partial['command_seconds']) == live['robot_commands'] == 4
    programs = (episode / 'programs.jsonl').read_text().splitlines()
    assert len(programs)==1
    record = json.loads(programs[0])
    assert record['source']==VISION_PROGRAM and record['commands']==4 and not record['error']
    # Programs share the physical scene, never Python variables.
    assert run(session, 'print(probe_step)', error=True)['robot_commands'] == 4
    assert 'recovered 4' in run(session, "print('recovered', robot.state()['robot_commands'])")['output']
    final = session.post('/finish', {})
    assert final['success'] and final['seconds'] > 0 and final['calls'] is None
    assert final['autosave']['status'] == 'saved'
    saved = json.loads((episode / 'run.json').read_text())
    assert saved['status'] == 'finished' and saved['seconds'] == final['seconds']
    assert saved['model'] == driver and saved['mode'] == 'code'
    assert saved['commands'] == partial['commands'] and saved['frame_count'] > 1
    assert (episode / saved['replay']).stat().st_size > 0
    reject_execution(session)
    print(driver, 'passed', live['output'].strip(), flush=True)
    return saved['commands']


def check_http(session):
    with ThreadingHTTPServer(('127.0.0.1',0), Handler) as http:
        http.session = session
        thread = threading.Thread(target=http.serve_forever,daemon=True)
        thread.start()
        client = Client(http.server_port)
        try:
            with urlopen(client.url + '/',timeout=4) as r:
                assert 'Run Python' in r.read().decode()
            assert client.state()['python'] and client.state()['mode']=='code'
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending = pool.submit(client.python, 'while True: pass')
                deadline = time.monotonic() + 5
                while not client.state()['python_busy']:
                    assert time.monotonic()<deadline
                    time.sleep(.02)
                time.sleep(.35)
                client.stop()
                stopped = pending.result(timeout=3)
                assert stopped['python_error'] and 'Stopped' in stopped['output']
            src = 'print(robot.image("side").shape)'
            state = client.python(src)
            assert state['output']=='(600, 800, 3)' and client.state()['source']==src
            assert client.run('print(42)')['output']=='42'
        finally:
            http.shutdown()
            thread.join()
    try:
        execute('while True: pass', None, threading.Event(), timeout=.45)
    except RuntimeError as exc:
        assert 'limit' in str(exc)
    else:
        raise AssertionError('Missing timeout')
    print('HTTP, Stop, restart and program deadline passed',flush=True)


def check_target_change(session):
    session.reset('redirect','sandbox','code',0)
    # Fixed seed pickup fixture. Only the changing RGB image triggers the sixth action.
    result = run(session, """
import numpy as np
import cv2
def blue_x():
    rgb = robot.image("side")
    y,x = np.where(cv2.inRange(rgb, (0,25,145), (125,160,255)) > 0)
    return x.mean()
before = blue_x()
robot.hover()
robot.move_xy(327,299)
robot.pick_z()
robot.close()
robot.hover()
after = blue_x()
if abs(after-before)>30:
    robot.wait()
    print("shift observed",round(before,1),round(after,1))
""")
    assert result['robot_commands']==6 and 'shift observed' in result['output']
    assert not {'changed','stage'} & result.keys()
    print(result['output'],flush=True)


def check():
    with TemporaryDirectory(prefix='rua-python-test-') as tmp:
        folder = Path(tmp)
        session = Session(folder)
        try:
            assert session.state()['python']
            check_http(session)
            check_target_change(session)
            session.reset('precision','sandbox','joystick')
            reject_execution(session)
            session.reset('precision', 'sandbox', 'code', 0)
            for source in ('if :', 'import os', 'import socket', 'open("no_file")',
                           'np.zeros((100000,100000))', 'np.array([0], dtype="object")', 'print(1 / 0)', "robot.image('top')",
                           'robot.open()', 'robot.jog(51, 0, 0)', 'robot.jog(0, 0, 5)'):
                assert run(session, source, error=True)['robot_commands'] == 0
            limit = run(session, 'for i in range(33):\n    robot.wait()', error=True)
            assert limit['robot_commands'] == len(session.history) == 32, limit['output']
            assert run(session, 'robot.wait()')['robot_commands'] == 33
            assert not (folder / 'episodes').exists()
            print('Python errors, motion limits and command budget passed', flush=True)

            astra = check_scored(session, folder, 'astra')
            skydive = check_scored(session, folder, 'skydive')
            assert astra == skydive
            with (folder / 'results.csv').open() as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == 2 and {r['model'] for r in rows} == {'astra', 'skydive'}
            assert all(r['calls'] == '' and r['robot_commands'] == '4' for r in rows)
            assert (folder / 'scorecard.md').stat().st_size > 0

            session.reset('precision', 'skydive', 'joystick', 0)
            session.post('/start', {})
            reject_execution(session)
            assert session.post('/act', {'op': 'wait'})['robot_commands'] == 1
            session.post('/finish', {})
            print('Driver parity, autosave and Joystick separation passed', flush=True)
        finally:
            session.close()


if __name__ == '__main__':
    check()
