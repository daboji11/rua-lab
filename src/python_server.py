"""Alternate RUA console with the same simulation and a shared WASI coding interface."""
from __future__ import annotations

import json
import logging
import threading

import server
import cv2
import numpy as np
import python_runtime

CAMERAS = {"main":"/view.jpg", "side":"/side.jpg", "pair":"/pair.jpg"}
MAX_COMMANDS = 32


class Session(server.Session):
    initial_mode = "code"

    def __init__(self, logdir, budget=60):
        self.running = None
        self.source = self.output = ""
        self.python_error = False
        super().__init__(logdir, budget)

    def reset(self, task, model, mode, seed=0):
        if self.running is not None:
            raise RuntimeError("Stop the program before resetting")
        super().reset(task, model, mode, seed)
        self.source = self.output = ""
        self.python_error = False
        return self.state()

    def state(self):
        s = super().state()
        if self.mode == "code":
            s.update(python=True, python_busy=self.running is not None,
                     python_error=self.python_error, output=self.output, source=self.source)
            # Same live precision as the console. No raw simulator telemetry.
            s["eef"] = [round(x, 3) for x in s["eef"]]
            for key in ("width", "step", "reward"):
                s.pop(key, None)
        return s

    def read_robot(self):
        s = self.current[0]
        return dict(xyz_mm=[round(v*1000) for v in s["eef"]], grip=s["grip"],
                    robot_commands=len(self.history), success=s["success"])

    def _call(self, name, args, kwargs):
        if name == "state" and not args and not kwargs:
            return self.read_robot()
        if name == "image":
            if len(args)>1 or (args and kwargs) or set(kwargs)-{"camera"}:
                raise ValueError("Use robot.image('main'), 'side' or 'pair'")
            camera = args[0] if args else kwargs.get("camera", "main")
            if type(camera) is not str or camera not in CAMERAS:
                raise ValueError("Camera must be main, side or pair")
            jpeg = self.current[1][CAMERAS[camera]]
            frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if name not in server.OPS:
            raise ValueError("Unknown robot method")
        if len(self.history)-self.start_count >= MAX_COMMANDS:
            raise ValueError(f"Reached the {MAX_COMMANDS}-command limit for one program")
        keys = server.OPS[name]
        if len(args)>len(keys) or set(kwargs)-set(keys[len(args):]):
            raise ValueError(f"Expected robot.{name}({', '.join(keys)})")
        motion = server.validate(dict(op=name, **dict(zip(keys,args)), **kwargs))
        self.execute_commands([motion])
        return self.read_robot()

    def post(self, path, data):
        if path=="/stop":
            if data != {} or self.mode!="code" or self.started is None or self.ended is not None:
                raise ValueError("Stop is available during a Code run")
            stop = self.running
            if stop is not None:
                stop.set()
            return self.state()
        if self.running is not None:
            raise RuntimeError("Robot busy")
        if path not in ("/python","/code"):
            return super().post(path, data)
        if self.mode!="code" or self.started is None or self.ended is not None:
            raise ValueError("Python requires an active Code run")
        if not isinstance(data,dict) or set(data)!={"code"}:
            raise ValueError("Submit a code string")
        source=data["code"]
        if not isinstance(source,str) or not source.strip() or len(source)>8192:
            raise ValueError("Enter 1 to 8192 characters of Python")
        self.start_count = len(self.history)
        seconds = self.state()["seconds"]
        self.source, self.output, self.python_error = source, "", False
        self.running = threading.Event()
        try:
            try:
                printed, error = python_runtime.execute(source,self._call,self.running)
            except (RuntimeError, ValueError, OSError, RecursionError) as exc:
                printed, error = "", str(exc)
            self.python_error = bool(error)
            self.output = "\n".join(x for x in (printed.rstrip(),error) if x)
            if self.episode:
                record = dict(start_seconds=seconds, end_seconds=self.state()["seconds"],
                              source=source, output=self.output, error=self.python_error,
                              commands=len(self.history)-self.start_count)
                try:
                    with (self.episode.folder/"programs.jsonl").open("a",encoding="utf8") as out:
                        out.write(json.dumps(record)+"\n")
                except OSError:
                    self.episode.status = "error"
                    logging.exception("Unable to record program")
        finally:
            self.running = None
        return self.state()


class Handler(server.Handler):
    page = "python.html"
    max_json_bytes = 128 * 1024

    def dispatch(self, app, path, data):
        # Cancellation must be possible while the request thread owns the scene.
        if path == "/stop":
            return self.reply(app.post(path,data))
        return super().dispatch(app,path,data)


if __name__ == "__main__":
    python_runtime.command()
    server.serve(Session, Handler, port=8770)
