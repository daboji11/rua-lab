"""Local RUA console. Start with python src/server.py"""
from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

# The tiny OSC matrices are much faster without spawning a BLAS team per tick.
for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import cv2

from autosave import Episode
from control import Robot
from precision import Robot as PrecisionRobot

ROOT = Path(__file__).resolve().parent
TASKS = {"precision":"Precision push","door":"Swing gate","redirect":"Target shift","stack":"Stack",
         "lift":"Practice · lift", "move_left":"Practice · transfer", "line_up":"Practice · line up"}
GOALS = {"precision":"Push red along the table. Let its center settle inside the blue inner ring (≤ {radius} mm). XY only.",
         "redirect":"Lift red. Place its center inside the active blue inner ring (≤ {radius} mm), release and retreat.",
         "door":"Push the yellow end past the green line ({target:g}°), then back away and let the gate settle.",
         "lift":"Grasp the red cube and lift it off the table.",
         "move_left":"Set the red cube inside the ring, open and retreat.",
         "line_up":"Place red in the ring 110 mm left of green. Open and retreat.",
         "stack":"Place red on green and release. Retreat to inspect."}
OPS = {"move_xy":("x","y"), "jog":("dx","dy","dz"), **{k:() for k in
       ("hover","pick_z","place_z","open","close","up","down","wait")}}
MODES = {("astra","code"), ("skydive","code"), ("skydive","joystick"),
         ("sandbox","code"), ("sandbox","joystick")}


def validate(cmd):
    if not isinstance(cmd,dict) or not isinstance(cmd.get("op"),str) or cmd["op"] not in OPS:
        raise ValueError("Unknown command")
    op = cmd["op"]
    args = {k:v for k,v in cmd.items() if k != "op"}
    if set(args) - set(OPS[op]):
        raise ValueError("Unexpected argument")
    if op == "move_xy" and (len(args)!=2 or any(type(v)!=int or not 0<=v<600 for v in args.values())):
        raise ValueError("Use integer workspace coordinates 0..599")
    if op == "jog" and (not args or any(type(v) not in (int,float) or not -50<=v<=50 for v in args.values())):
        raise ValueError("Use jog deltas within 50 mm")
    return cmd


def parse_code(code):
    """Parse only robot.method(number, ...) lines. Never execute pasted Python."""
    if not isinstance(code,str) or len(code)>4096:
        raise ValueError("Enter at most 4096 characters")
    body = ast.parse(code).body
    if not 1<=len(body)<=32:
        raise ValueError("Use 1 to 32 robot calls")
    result = []
    for node in body:
        if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
            raise ValueError("Expected a robot method call")
        call = node.value
        f = call.func
        if not (isinstance(f, ast.Attribute) and isinstance(f.value,ast.Name)
                and f.value.id=="robot" and f.attr in OPS):
            raise ValueError("Only documented robot methods allowed")
        keys = OPS[f.attr]
        if len(call.args)>len(keys):
            raise ValueError("Too many parameters")
        args = dict(zip(keys,call.args))
        for kw in call.keywords:
            if kw.arg in args or kw.arg not in keys:
                raise ValueError("Unexpected or duplicate keyword")
            args[kw.arg] = kw.value
        result.append(validate({"op":f.attr,**{k:ast.literal_eval(v) for k,v in args.items()}}))
    return result


class Session:
    initial_mode = "joystick"

    def __init__(self, logdir, budget=60):
        self.logdir = Path(logdir)
        self.budget = budget
        self.lock = threading.Lock()
        self.bot = None
        self.episode = None
        self.rev = 0
        self.reset(task="precision", model="sandbox", mode=self.initial_mode, seed=0)

    def reset(self, task, model, mode, seed=0):
        if task not in TASKS or (model,mode) not in MODES or type(seed)!=int or not 0<=seed<2**32:
            raise ValueError("Invalid task, agent, mode or seed")
        factory = PrecisionRobot if task=="precision" else Robot
        if task=="redirect":
            from redirect_task import Robot as factory
        if task=="door":
            from door_task import Robot as factory
        # Capture time before loading the replacement scene. Invalid resets
        # and failed scene construction leave the current run intact.
        previous = self.state() if self.episode and not self.episode.finished else None
        new = factory(task, seed)
        if previous is not None:
            self.episode.end(previous, self.history, "aborted")
        self.episode = None
        if self.bot:
            self.bot.close()
        self.bot = new
        self.model, self.mode = model, mode
        self.started = self.ended = None
        self.history = []
        self.refresh(new)
        if model=="sandbox":
            self.started = time.monotonic()
        self.bot.on_frame = self.frame
        return self.state()

    def close(self):
        with self.lock:
            if self.episode and not self.episode.finished:
                self.episode.end(self.state(), self.history, "aborted")
            self.bot.close()

    def frame(self, robot):
        if robot.bench.steps % 4 == 0:
            self.refresh(robot)

    def refresh(self, bot):
        def jpg(rgb):
            return cv2.imencode(".jpg",rgb[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,91])[1].tobytes()
        self.rev += 1
        info = dict(bot.snapshot(),model=self.model,mode=self.mode,rev=self.rev,tasks=TASKS,
                    goal=GOALS[bot.task],budget=self.budget,calls=None)
        if "tolerance_mm" in info:
            info["goal"]=info["goal"].format(radius=info["tolerance_mm"])
        if bot.task=="door":
            # During play, both drivers must judge the moving gate from the same image.
            if not info["done"]:
                info.pop("angle_deg", None)
            info["goal"]=GOALS["door"].format(target=info["target_deg"])
        info["robot_commands"]=len(self.history)
        # Render at the same physics tick and publish as one revision. A
        # client fetching a pair never mixes different positions in motion.
        main, side = bot.view(), bot.view("side")
        self.current = (info, {"/view.jpg": jpg(main), "/side.jpg": jpg(side),
                               "/pair.jpg": jpg(cv2.hconcat([main, side]))})

        if self.episode:
            self.episode.frame(info["step"], self.current[1]["/pair.jpg"])

    def state(self):
        if self.started is None:
            data={k:self.current[0][k] for k in ("model","mode","tasks","budget","rev")}
            return dict(data,started=False,done=False,seconds=0,goal="",eef=[0,0,0],grip="",
                        success=False,commands=0,robot_commands=0,over_budget=False,calls=None)
        seconds = (self.ended or time.monotonic())-self.started
        snapshot = dict(self.current[0],started=True,seconds=round(seconds,3),over_budget=seconds>=self.budget)
        if self.episode:
            snapshot["autosave"] = self.episode.public()
        return snapshot

    def post(self, path, data):
        if not isinstance(data,dict):
            raise ValueError("Expect JSON object")
        if path=="/reset":
            return self.reset(**data)
        if self.ended is not None:
            raise ValueError("Session finished. Reset to start another.")
        if path=="/start":
            if self.started is not None:
                raise ValueError("Already started")
            try:
                self.episode = Episode(self.logdir, self.current[0])
            except OSError as exc:
                raise RuntimeError("Cannot create the run folder. Check the log directory.") from exc
            self.episode.frame(self.current[0]["step"], self.current[1]["/pair.jpg"])
            self.started=time.monotonic()
            self.rev+=1
            self.current[0]["rev"]=self.rev
            self.episode.checkpoint(self.state(), self.history)
            return self.state()
        if self.started is None:
            raise ValueError("Reveal the task with /start first")
        if path=="/finish":
            if set(data)-{"calls"}:
                raise ValueError("Unknown finish parameter")
            calls=data.get("calls")
            if calls is not None and (type(calls)!=int or calls<0):
                raise ValueError("Use an observed count or null")
            self.ended=time.monotonic()
            self.bot.act({"op":"done"})
            self.refresh(self.bot)
            self.current[0]["calls"]=calls
            if self.episode:
                self.episode.end(self.state(), self.history, "finished")
            return self.state()
        if path=="/code" and self.mode=="code":
            commands=parse_code(data.get("code"))
        elif path=="/act" and self.mode=="joystick":
            command=validate(data)
            if command["op"]=="move_xy":
                raise ValueError("Joystick accepts relative movement only. Use the stick or arrows.")
            commands=[command]
        else:
            raise ValueError("Wrong endpoint for selected mode")
        return self.execute_commands(commands)

    def execute_commands(self, commands):
        if self.bot.task in ("precision", "door") and any(c["op"] not in ("move_xy","jog","wait") or c.get("dz",0)!=0 for c in commands):
            raise ValueError("Height and grip are locked. Use XY or wait.")
        # Scene changes never cancel commands already chosen by the driver.
        for cmd in commands:
            self.bot.act(cmd)
            self.history.append(cmd)
            self.refresh(self.bot)
            if self.episode:
                self.episode.checkpoint(self.state(), self.history)
        return self.state()


class Handler(BaseHTTPRequestHandler):
    page = "index.html"
    max_json_bytes = 16384

    def dispatch(self, app, path, data):
        if not app.lock.acquire(False):
            return self.reply({"error":"Robot busy"},status=409)
        try:
            result=app.post(path,data)
        finally:
            app.lock.release()
        self.reply(result)

    def log_message(self,*args):
        pass

    def reply(self, value, kind="application/json", status=200):
        if kind=="application/json":
            value=json.dumps(value,allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type",kind)
        self.send_header("Content-Length",str(len(value)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Frame-Options","DENY")
        self.end_headers()
        self.wfile.write(value)

    def route(self):
        allowed={f"{h}:{self.server.server_port}" for h in ("localhost","127.0.0.1")}
        if self.headers.get("Host") not in allowed or self.headers.get("Origin") not in (None,"http://"+self.headers["Host"]):
            self.send_error(403)
            return
        path=urlsplit(self.path).path
        app=self.server.session
        if self.command=="GET":
            if path=="/":
                return self.reply((ROOT/self.page).read_bytes(),"text/html; charset=utf-8")
            if path=="/state":
                return self.reply(app.state())
            episode = app.episode
            if app.ended is not None and episode and episode.status=="saved":
                if path=="/scorecard.md":
                    return self.reply((app.logdir/"scorecard.md").read_bytes(),"text/plain; charset=utf-8")
                if path=="/results.csv":
                    return self.reply((app.logdir/"results.csv").read_bytes(),"text/csv; charset=utf-8")
                if episode.video and path==f"/{episode.id}/{episode.video}":
                    video = episode.folder / episode.video
                    with video.open("rb") as stream:
                        self.send_response(200)
                        self.send_header("Content-Type","application/octet-stream")
                        self.send_header("Content-Disposition",f'attachment; filename="{episode.id}{video.suffix}"')
                        self.send_header("Content-Length",str(os.fstat(stream.fileno()).st_size))
                        self.send_header("Cache-Control","no-store")
                        self.end_headers()
                        shutil.copyfileobj(stream, self.wfile)
                    return
            _, images = app.current
            if path in images:
                if app.started is None:
                    return self.reply({"error":"Task not revealed"},status=409)
                return self.reply(images[path],"image/jpeg")
            return self.send_error(404)
        try:
            size=int(self.headers.get("Content-Length","0"))
            if self.headers.get_content_type()!="application/json" or not 0<size<=self.max_json_bytes:
                raise ValueError(f"Expected JSON up to {self.max_json_bytes//1024} KiB")
            self.dispatch(app,path,json.loads(self.rfile.read(size)))
        except (ValueError,TypeError,RuntimeError,SyntaxError,RecursionError) as exc:
            self.reply({"error":str(exc)},status=400)

    do_GET=do_POST=route


def serve(session_type=Session, handler_type=Handler, port=8765):
    parser=argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=port)
    parser.add_argument("--logdir",type=Path,default=ROOT.parent/"runs")
    parser.add_argument("--budget",type=int,default=60,help="Display-only soft budget in seconds")
    args=parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1",args.port),handler_type) as server:
        server.session=session_type(args.logdir,args.budget)
        print(f"http://127.0.0.1:{server.server_port}/",flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.session.close()


if __name__=="__main__":
    serve()
