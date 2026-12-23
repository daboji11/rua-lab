# RUA Lab · Robot Use Agents in Simulation

Two AI agents control a simulated Panda arm. **Astra 6.3** writes Python commands. **Skydive** operates an on-screen joystick. Watch the blue target in **Target Shift** move after the arm lifts the block.

| Astra 6.3 · Python | Skydive · Joystick |
| --- | --- |
| [![Target Shift — the arm picks up a block and follows the moving target](media/gifs/Target-Shift-Astra-6.3.gif)](media/gifs/Target-Shift-Astra-6.3.gif) | [![Precision Push — joystick inputs nudge a block into a 12 mm target](media/gifs/Precision-Push-Skydive.gif)](media/gifs/Precision-Push-Skydive.gif) |
| [![Stack — the arm places red on green and releases](media/gifs/Stack-Astra-6.3.gif)](media/gifs/Stack-Astra-6.3.gif) | [![Swing Gate — the arm pushes a hinged gate past the green line](media/gifs/Swing-Gate-Skydive.gif)](media/gifs/Swing-Gate-Skydive.gif) |

Click a GIF to enlarge it. The Python animations replay [the actual submissions](traces/) line by line. The joystick clips show [recorded Sandbox sessions](media/joystick/). Both are sped up and show different tasks.

## How it works

RUA Lab uses **MuJoCo** and **robosuite** to simulate the arm, gripper and tabletop objects. A [C++ renderer](src/observer.cpp) produces two synchronized RGB views. The [Python console](src/python_server.py) accepts short programs that can inspect the cameras, read gripper state and issue several commands. The [joystick console](src/server.py) sends relative movements from the browser.

The task checks run inside the simulator. Precision Push and Target Shift use a 12 mm center-to-center tolerance. Stack requires a stable release. Swing Gate requires the yellow tip to pass 70° and the arm to withdraw.

## Run locally

Tested on Apple silicon with Python 3.11 and a C++17 compiler. The renderer builds on first use. Launch the joystick console from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/server.py
```

Open [the joystick console](http://127.0.0.1:8765/) and select **Sandbox · Joystick**. The server runs the simulation. You can try it yourself without a model or an API key.

For the full Python editor, also install Node.js 24 and a WASI build of CPython 3.13. Set `RUA_WASI_ROOT` to the directory containing `python.wasm` and `lib/python3.13/` if the runtime is not detected. Run `python src/python_server.py` and open [the Python console](http://127.0.0.1:8770/). Each submission starts a fresh interpreter while the robot keeps its state.

Try this in the editor to inspect both cameras.

```python
for view in ("main", "side"):
    print(view, robot.image(view).shape)
print(robot.state())
```

## Inspect a run

Each row links to one seed-0 Python run. The traces include submitted programs, robot commands and task outcomes. The Swing Gate run included a connection interruption, so its elapsed time includes downtime.

| Task | Robot commands | Python trace | Two-camera replay |
| --- | ---: | --- | --- |
| Target Shift | 11 | [JSON](traces/redirect.json) | [MP4](media/redirect.mp4) |
| Precision Push | 3 | [JSON](traces/precision.json) | [MP4](media/precision.mp4) |
| Stack | 13 | [JSON](traces/stack.json) | [MP4](media/stack.mp4) |
| Swing Gate | 12 | [JSON](traces/door.json) | [MP4](media/door.mp4) |

Scored episodes save camera frames, commands and results under `runs/`. Git ignores this directory. Run the checks from the repository root with the virtual environment active. The second check also needs the Python editor dependencies.

```bash
PYTHONPATH=src python tests/check.py
PYTHONPATH=src python tests/check_python.py
```
