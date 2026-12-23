"""One disposable WASI Python per program. All host operations cross a narrow JSON channel."""
from __future__ import annotations

import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import time

import cv2
import numpy as np

from vision_ops import compute

ROOT = Path(__file__).resolve().parent
TIMEOUT = 60
MAX_ARRAY_BYTES = 128 * 1024 * 1024
MAX_LINE = 65536
CV_CONSTANTS = {k:getattr(cv2,k) for k in """
    COLOR_RGB2HSV COLOR_RGB2BGR COLOR_RGB2GRAY COLOR_BGR2RGB COLOR_BGR2HSV
    COLOR_BGR2GRAY COLOR_HSV2RGB COLOR_HSV2BGR COLOR_GRAY2RGB COLOR_GRAY2BGR
    RETR_EXTERNAL RETR_LIST RETR_TREE RETR_CCOMP CHAIN_APPROX_SIMPLE CHAIN_APPROX_NONE
    MORPH_OPEN MORPH_CLOSE MORPH_ERODE MORPH_DILATE THRESH_BINARY THRESH_BINARY_INV
""".split()}


def command():
    """Use the installed runtime without copying third-party binaries into the repo."""
    home = Path.home()
    node = shutil.which("node")
    if not node:
        node = next(iter(sorted(home.glob(".nvm/versions/node/v*/bin/node"), reverse=True)), None)
    if not node:
        raise RuntimeError("Node.js 24 is required for the WebAssembly worker")
    path = os.getenv("RUA_WASI_ROOT")
    choices = [Path(path)] if path else sorted(home.glob(
        ".vscode/extensions/ms-python.vscode-pylance-*/dist/wasi/python-3.13.*/python.wasm"),
        key=lambda p: int(p.parent.name.rsplit(".", 1)[-1]), reverse=True)
    for choice in choices:
        root = choice.parent if choice.name == "python.wasm" else choice
        if (root / "python.wasm").is_file() and (root / "lib/python3.13").is_dir():
            return [str(node), "--no-warnings", "--wasm-max-mem-pages=3072",
                    "--max-old-space-size=64", "wasm_runner.cjs", str(root.resolve()), "guest.py"]
    raise RuntimeError("Set RUA_WASI_ROOT to a WASI CPython 3.13 directory containing python.wasm and lib/")


class Bridge:
    """Store only this program's public RGB data and derived arrays on the native side."""
    def __init__(self, robot):
        self.robot = robot
        self.arrays = {}
        self.serial = self.used = 0

    def pack(self, value):
        if isinstance(value, np.ndarray):
            if value.dtype.kind not in 'buif':
                raise ValueError("Only numerical arrays are supported")
            self.used += value.nbytes
            if self.used > MAX_ARRAY_BYTES or len(self.arrays) >= 1024:
                raise ValueError("Too much live array data")
            self.serial += 1
            self.arrays[self.serial] = value
            return {"ref":self.serial, "dtype":str(value.dtype), "shape":value.shape}
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, tuple):
            return {"tuple":[self.pack(v) for v in value]}
        if isinstance(value, list):
            return [self.pack(v) for v in value]
        if isinstance(value, dict):
            return {k:self.pack(v) for k,v in value.items()}
        return value

    def unpack(self, x):
        if isinstance(x, list):
            return [self.unpack(v) for v in x]
        if not isinstance(x, dict):
            return x
        if set(x)=={"ref"} and type(x["ref"]) is int:
            return self.arrays[x["ref"]]
        if set(x)=={"slice"} and len(x["slice"])==3 and all(
                a is None or type(a) is int for a in x["slice"]):
            return slice(*x["slice"])
        if set(x)=={"tuple"}:
            return tuple(self.unpack(i) for i in x["tuple"])
        if set(x)=={"ellipsis"}:
            return Ellipsis
        raise ValueError("Unsupported value")

    def handle(self, message):
        name, args, kwargs, dead = message
        if not (type(name) is str and type(args) is list and type(kwargs) is dict
                and type(dead) is list and all(type(k) is int for k in dead)):
            raise ValueError("Invalid call")
        for k in dead:
            if k in self.arrays:
                self.used -= self.arrays.pop(k).nbytes
        args = tuple(self.unpack(i) for i in args)
        kw = {k:self.unpack(v) for k,v in kwargs.items()}
        if name.startswith("robot."):
            result = self.robot(name[6:], args, kw)
        elif name == "array_repr" and len(args)==1 and isinstance(args[0], np.ndarray):
            result = np.array2string(args[0], threshold=36, edgeitems=2)[:1536]
        else:
            result = compute(name, args, kw)
        return self.pack(result)


def _exchange(process, initial, bridge, stop, timeout):
    # Never block on an uncooperative worker. A stop lets an in-flight robot
    # primitive settle and be checkpointed before any further program action.
    end = time.monotonic()+timeout
    read, write = process.stdout.fileno(), process.stdin.fileno()
    os.set_blocking(write, False)
    packet = (json.dumps(initial)+"\n").encode()
    incoming = bytearray()
    for _ in range(4097):
        while packet or b"\n" not in incoming:
            if stop.is_set():
                raise RuntimeError("Stopped by operator")
            if time.monotonic() >= end:
                raise RuntimeError(f"Stopped at the {timeout} s program limit")
            ready, writable, _ = select.select([read], [write] if packet else [], [], .05)
            if writable:
                packet = packet[os.write(write, packet[:4096]):]
            if ready:
                chunk = os.read(read, MAX_LINE)
                if not chunk:
                    raise RuntimeError("Python worker ended without a result")
                incoming.extend(chunk)
                if len(incoming) > MAX_LINE:
                    raise RuntimeError("Python message too large")
        line, _, incoming = incoming.partition(b"\n")
        msg = json.loads(line)
        if not isinstance(msg,list):
            raise ValueError("Invalid worker response")
        if len(msg)==3 and msg[0]=="done" and all(type(s) is str for s in msg):
            return msg[1][:4096], msg[2][:600]
        if stop.is_set() or time.monotonic() >= end:
            raise RuntimeError("Program stopped")
        try:
            result = bridge.handle(msg)
            packet = (json.dumps({"value":result},allow_nan=False)+"\n").encode()
            if len(packet)>MAX_LINE:
                raise ValueError("Result too large. Reduce it before printing.")
        except (ValueError, KeyError, TypeError, IndexError, OverflowError, ArithmeticError, cv2.error) as exc:
            packet = (json.dumps({"error":str(exc)[:400]})+"\n").encode()
    raise RuntimeError("Too many Python operations. Use array operations instead of pixel loops.")


def execute(source, robot, stop, timeout=TIMEOUT):
    with subprocess.Popen(command(), cwd=ROOT, env={}, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, bufsize=0, close_fds=True) as process:
        try:
            return _exchange(process, {"constants":CV_CONSTANTS, "code":source}, Bridge(robot), stop, timeout)
        finally:
            if process.poll() is None:
                process.kill()
