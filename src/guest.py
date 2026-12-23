"""Trusted bootstrap for CPython inside wasm_runner.cjs. Never run user code on the host."""
import builtins
import io
import json
import math
import sys
import types

# Bootstrap imports must finish before the first read, which seals the WASI mount.
reader, writer = sys.stdin, sys.stdout
released = []


def encode(x):
    if isinstance(x, type):
        return {int: "int64", float: "float64", bool: "bool"}[x]
    if isinstance(x, Array):
        return {"ref": x.ref}
    if isinstance(x, slice):
        return {"slice": [x.start, x.stop, x.step]}
    if x is Ellipsis:
        return {"ellipsis": True}
    if isinstance(x, tuple):
        return {"tuple": [encode(v) for v in x]}
    if isinstance(x, list):
        return [encode(v) for v in x]
    return x


def decode(x):
    if isinstance(x, dict):
        if "ref" in x:
            return Array(x)
        if "tuple" in x:
            return tuple(decode(i) for i in x["tuple"])
        return {k: decode(v) for k, v in x.items()}
    if isinstance(x, list):
        return [decode(i) for i in x]
    return x


def rpc(name, *args, **kw):
    message = [name, [encode(v) for v in args], {k: encode(v) for k,v in kw.items()}, released]
    writer.write(json.dumps(message, allow_nan=False) + "\n")
    writer.flush()
    released.clear()
    result = json.loads(reader.readline())
    if "error" in result:
        raise ValueError(result["error"])
    return decode(result["value"])


def call(name):
    def remote(*args, **kw):
        return rpc(name, *args, **kw)
    return remote


class Array:
    """Proxy for an episode-local numerical array. Arithmetic stays vectorized."""

    def __init__(self, signature):
        self.ref = signature["ref"]
        self.shape = tuple(signature["shape"])
        self.ndim = len(self.shape)
        self.size = math.prod(self.shape)
        self.dtype = signature["dtype"]

    def __del__(self):
        released.append(self.ref)

    def __len__(self):
        return self.shape[0]

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *a, **kw: rpc("arr." + name, self, *a, **kw)

    def __bool__(self):
        if self.size != 1:
            raise ValueError("Use .any() or .all() on an array")
        return bool(self.item())

    def __repr__(self):
        return rpc("array_repr", self)

    __getitem__ = call("arr.getitem")
    __float__ = lambda self: float(self.item())
    __int__ = lambda self: int(self.item())
    T = property(lambda self: self.transpose())


def reversed_op(name):
    return lambda self, other: rpc(name, other, self)


for op in "add sub mul truediv floordiv mod matmul lt le eq ne gt ge and or xor neg abs invert".split():
    key = "op." + (op + "_" if op in {"and", "or"} else op)
    setattr(Array, "__" + op + "__", call(key))
    setattr(Array, "__r" + op + "__", reversed_op(key))


class DType(str):
    def __call__(self, value):
        return np.asarray(value, dtype=str(self))


def namespace(name):
    m = types.ModuleType(name)
    def method(key):
        if key.startswith("_"):
            raise AttributeError(key)
        return call(name + "." + key)
    m.__getattr__ = method
    return m


robot = namespace("robot")
np = namespace("np")
np.linalg = namespace("np.linalg")
np.ndarray = Array
np.pi = math.pi
for dtype in "uint8 uint16 int8 int16 int32 int64 float32 float64 bool".split():
    setattr(np, dtype, DType(dtype))
cv2 = namespace("cv2")
allowed = {"numpy": np, "numpy.linalg": np.linalg, "cv2": cv2, "math": math}


def limited_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name not in allowed:
        raise ImportError("Available modules: numpy, cv2, math")
    return allowed[name if fromlist else name.split(".")[0]]


class Output(io.StringIO):
    def write(self, text):
        if self.tell() < 4096:
            super().write(text[:4096-self.tell()])
        return len(text)


def main():
    config = json.loads(reader.readline())
    for name, value in config["constants"].items():
        setattr(cv2, name, value)
    output = Output()
    sys.stdout = sys.stderr = output
    tools = {k:v for k,v in vars(builtins).items() if k not in
             {"open","input","exec","eval","compile","breakpoint","help"}}
    tools["__import__"] = limited_import
    environment = dict(__builtins__=tools, __name__="__main__", robot=robot, np=np,
                       numpy=np, cv2=cv2, math=math)
    error = ""
    try:
        # This is the only user execution site, in disposable WASM, after sealing.
        exec(compile(config["code"], "<robot>", "exec"), environment)
    except BaseException as exc:
        line = getattr(exc, "lineno", None)
        trace = exc.__traceback__
        while trace:
            if trace.tb_frame.f_code.co_filename == "<robot>":
                line = trace.tb_lineno
            trace = trace.tb_next
        error = (f"Line {line} · " if line else "") + f"{type(exc).__name__}: {str(exc)[:500]}"
    writer.write(json.dumps(["done", output.getvalue(), error]) + "\n")
    writer.flush()


if sys.platform != "wasi":
    raise RuntimeError("Only launch this bootstrap through wasm_runner.cjs")
main()
