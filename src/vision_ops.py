"""Small numeric RPC surface for the WASI robot worker. No guest code runs here."""
import math
import operator

import cv2
import numpy as np


_LIMIT = 3_000_000  # A pair of RGB frames has 2,880,000 entries.
_DTYPES = {s: np.dtype(s) for s in (
    'bool', 'uint8', 'uint16', 'int8', 'int16', 'int32', 'int64', 'float32', 'float64'
)}
_SCALARS = tuple(dt.type for dt in _DTYPES.values())
_BINARY = {k: getattr(operator, k) for k in (
    'add', 'sub', 'mul', 'truediv', 'floordiv', 'mod', 'and_', 'or_', 'xor',
    'eq', 'ne', 'ge', 'gt', 'le', 'lt'
)}
_UNARY = {k: getattr(operator, k) for k in ('neg', 'pos', 'abs', 'invert')}
_REDUCE = {k: getattr(np, k) for k in (
    'sum', 'mean', 'median', 'min', 'max', 'argmin', 'argmax', 'std', 'any', 'all', 'count_nonzero'
)}
_COLORS = {getattr(cv2, 'COLOR_' + s) for s in (
    'RGB2BGR', 'BGR2RGB', 'RGB2GRAY', 'BGR2GRAY', 'GRAY2RGB', 'GRAY2BGR',
    'RGB2HSV', 'BGR2HSV', 'HSV2RGB', 'HSV2BGR'
)}


def _require(ok, reason='Unsupported arguments for this vision operation'):
    if not ok:
        raise ValueError(reason)


def _int(x):
    _require(type(x) is int or type(x) in _SCALARS and isinstance(x, np.integer))
    return int(x)


def _shape(dims, reshape=False):
    dims = tuple(map(_int, dims)) if type(dims) in (list, tuple) else (_int(dims),)
    _require(len(dims) <= 4 and all(d >= 0 or reshape and d == -1 for d in dims))
    _require(math.prod(max(1, n) for n in dims) <= _LIMIT, 'Array too large')
    return dims


def _type(name):
    _require(type(name) is str and name in _DTYPES, 'Expected a supported numeric dtype')
    return _DTYPES[name]


def _check(x, depth=0):
    """Bound nested literals, shapes and integers before NumPy sees them."""
    _require(depth < 8, 'Input too deeply nested')
    if type(x) is np.ndarray:
        _shape(x.shape)
        _require(x.dtype in _DTYPES.values() and not x.dtype.hasobject)
        return max(1, x.size)
    if type(x) in (tuple, list):
        _require(len(x) <= 65536)
        return 1 + sum(_check(v, depth+1) for v in x)
    if type(x) is slice:
        for v in (x.start, x.stop, x.step):
            if v is not None:
                _require(abs(_int(v)) < 2**62)
    elif type(x) is int:
        _require(-2**63 <= x < 2**63)
    elif type(x) is str:
        _require(len(x) <= 32)
    else:
        _require(x is None or x is Ellipsis or type(x) in (float, bool) + _SCALARS)
    return 1


def _array(x):
    a = np.asarray(x)
    _check(a)
    return a


def _broadcast(*values):
    operands = tuple(_array(x) for x in values)
    _shape(np.broadcast_shapes(*(a.shape for a in operands)))
    return operands


def _index(a, key):
    # Slices and bool masks can only shrink an array. Integer index arrays
    # also broadcast and can replicate entire rows, so bound that first.
    parts = list(key if type(key) is tuple else (key,))
    _require(len(parts) <= 8 and sum(k is Ellipsis for k in parts) <= 1)
    advanced = []
    for i, k in enumerate(parts):
        if type(k) in (list, tuple, np.ndarray):
            k = parts[i] = _array(k)
            _require(k.dtype.kind in 'bui')
            advanced.append(k)
        elif k is not None and k is not Ellipsis and type(k) is not slice:
            _int(k)
    if advanced:
        if any(k.dtype.kind == 'b' for k in advanced):
            _require(len(advanced) == 1 and advanced[0].ndim >= 1)
        else:
            dims = np.broadcast_shapes(*(k.shape for k in advanced))
            extra = a.ndim - sum(k is not None and k is not Ellipsis for k in parts)
            _require(extra >= 0)
            axes = []
            for k in parts:
                if k is Ellipsis:
                    axes.extend([slice(None)] * extra)
                elif k is not None:
                    axes.append(k)
            axes.extend([slice(None)] * (a.ndim - len(axes)))
            _shape(dims + tuple(n for n,k in zip(a.shape, axes) if type(k) is slice))
    result = a[tuple(parts)]
    _check(result)
    # A tiny view must not keep a discarded full frame alive outside the
    # worker's array budget.
    if type(result) is np.ndarray and result.size < a.size and not result.flags.owndata:
        return result.copy()
    return result


def _cv(name, image, *args, **kwargs):
    _require(type(image) is np.ndarray and image.size > 0)
    if name in ('boundingRect', 'contourArea', 'moments') and image.dtype in (np.int32, np.float32):
        _require(image.ndim in (2, 3) and image.shape[-1] == 2 and image.size <= 300000)
        _require(not args and not kwargs)
        if name == 'moments':
            return cv2.moments(image)
        return cv2.boundingRect(image) if name == 'boundingRect' else cv2.contourArea(image)
    _require(image.dtype == np.uint8 and image.ndim in (2, 3))
    _require(max(image.shape[:2]) <= 4096 and math.prod(image.shape[:2]) <= 1_000_000)
    _require(image.ndim == 2 or image.shape[2] in (1, 3))
    if name == 'inRange':
        lo, hi = args
        _require(not kwargs)
        def bound(v):
            if type(v) is np.ndarray and v.shape == image.shape:
                return v
            if type(v) in (tuple, list, np.ndarray):
                _require(len(v) <= 4)
                return tuple(float(t) for t in v)
            return float(v)
        return cv2.inRange(image, bound(lo), bound(hi))
    if name == 'cvtColor':
        code, = args
        _require(not kwargs and _int(code) in _COLORS)
        return cv2.cvtColor(image, int(code))
    if name == 'split':
        _require(not args and not kwargs)
        return cv2.split(image)
    if name in ('bitwise_and', 'bitwise_or', 'bitwise_not'):
        _require(set(kwargs) <= {'mask'})
        if 'mask' in kwargs:
            mask = kwargs['mask']
            _require(type(mask) is np.ndarray and mask.dtype == np.uint8 and mask.shape == image.shape[:2])
        if name == 'bitwise_not':
            _require(not args)
            return cv2.bitwise_not(image, **kwargs)
        other, = args
        _require(type(other) is np.ndarray and other.shape == image.shape and other.dtype == image.dtype)
        return (cv2.bitwise_and if name == 'bitwise_and' else cv2.bitwise_or)(image, other, **kwargs)
    if name == 'GaussianBlur':
        def blur(ksize, sigmaX, sigmaY=0):
            _require(type(ksize) in (tuple, list) and len(ksize) == 2)
            k = tuple(map(_int, ksize))
            _require(all(1 <= n <= 31 and n % 2 for n in k))
            _require(0 <= float(sigmaX) <= 100 and 0 <= float(sigmaY) <= 100)
            return cv2.GaussianBlur(image, k, float(sigmaX), sigmaY=float(sigmaY))
        return blur(*args, **kwargs)
    if name in ('morphologyEx', 'erode', 'dilate'):
        def morph(op, kernel, iterations=1):
            _require(_int(op) in (cv2.MORPH_OPEN, cv2.MORPH_CLOSE, cv2.MORPH_ERODE, cv2.MORPH_DILATE))
            _require(1 <= _int(iterations) <= 4)
            kernel = _array(kernel)
            _require(kernel.ndim == 2 and 1 <= min(kernel.shape) and max(kernel.shape) <= 11)
            return cv2.morphologyEx(image, int(op), kernel.astype('uint8'), iterations=int(iterations))
        if name != 'morphologyEx':
            args = (cv2.MORPH_ERODE if name == 'erode' else cv2.MORPH_DILATE, *args)
        return morph(*args, **kwargs)
    _require(image.ndim == 2)
    if name == 'moments':
        def moments(binaryImage=False):
            _require(type(binaryImage) is bool)
            return cv2.moments(image, binaryImage=binaryImage)
        return moments(*args, **kwargs)
    if name == 'threshold':
        threshold, value, method = args
        _require(not kwargs and _int(method) in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV))
        return cv2.threshold(image, float(threshold), float(value), int(method))
    if name == 'findContours':
        mode, method = args
        _require(not kwargs and _int(mode) in (cv2.RETR_LIST, cv2.RETR_EXTERNAL, cv2.RETR_TREE, cv2.RETR_CCOMP))
        _require(_int(method) in (cv2.CHAIN_APPROX_NONE, cv2.CHAIN_APPROX_SIMPLE))
        # Bound the number of potentially tiny contours before allocating them.
        fg = image != 0
        _require(np.count_nonzero(fg[:, 1:] != fg[:, :-1]) <= 30000, 'Mask too fragmented')
        return cv2.findContours(image, int(mode), int(method))
    _require(not args and not kwargs)
    if name == 'countNonZero':
        return cv2.countNonZero(image)
    if name == 'boundingRect':
        return cv2.boundingRect(image)
    raise ValueError('Unsupported OpenCV operation')


def compute(name, args, kwargs):
    """Dispatch only named, bounded numeric operations on decoded data."""
    _require(type(name) is str and type(args) is tuple and type(kwargs) is dict)
    _require(len(args) <= 8 and len(kwargs) <= 6 and all(type(k) is str for k in kwargs))
    _require(_check(args) + _check(tuple(kwargs.values())) <= 3*_LIMIT + 100)
    ns, _, fn = name.partition('.')
    if ns == 'cv2':
        return _cv(fn, *args, **kwargs)
    if name in ('op.matmul', 'np.matmul'):
        _require(not kwargs and len(args) == 2)
        a, b = map(_array, args)
        _require(1 <= a.ndim <= 2 and 1 <= b.ndim <= 2)
        _require(a.shape[-1] == b.shape[0])
        outer = _shape(a.shape[:-1] + b.shape[1:])
        _require(math.prod(outer) * a.shape[-1] <= 8_000_000)
        return a @ b
    if ns == 'op':
        _require(not kwargs)
        if fn in _BINARY and len(args) == 2:
            _broadcast(*args)
            # Keep Python scalar operands scalar for NumPy's dtype promotion.
            return _BINARY[fn](*(v if type(v) not in (list, tuple) else _array(v) for v in args))
        _require(fn in _UNARY and len(args) == 1)
        return _UNARY[fn](_array(args[0]))
    _require(ns in ('arr', 'np') and args)
    value, *rest = args
    if ns == 'arr':
        _require(type(value) is np.ndarray)
    if name in ('np.array', 'np.asarray', 'np.ones', 'np.zeros', 'arr.astype'):
        def create(dtype=None):
            dt = _type(dtype) if dtype is not None else None
            if fn in ('ones', 'zeros'):
                return (np.ones if fn == 'ones' else np.zeros)(_shape(value), dtype=dt)
            a = _array(value)
            if dt is not None:
                return a.astype(dt)
            return a.copy() if fn == 'array' else a
        return create(*rest, **kwargs)
    if name == 'np.stack':
        def stack(axis=0):
            _require(type(value) in (list, tuple) and 0 < len(value) <= 64)
            arrays = [_array(v) for v in value]
            _shape((len(arrays),) + arrays[0].shape)
            return np.stack(arrays, axis=_int(axis))
        return stack(*rest, **kwargs)
    if fn in ('clip', 'minimum', 'maximum') or name == 'np.where' and rest:
        _require(not kwargs and len(args) == (3 if fn in ('clip', 'where') else 2))
        return {'clip':np.clip, 'where':np.where, 'minimum':np.minimum, 'maximum':np.maximum}[fn](*_broadcast(*args))
    a = _array(value)
    if fn in _REDUCE:
        def reduce(axis=None, *, keepdims=False):
            _require(type(keepdims) is bool)
            if axis is not None:
                axis = tuple(map(_int, axis)) if type(axis) in (tuple, list) else _int(axis)
            return _REDUCE[fn](a, axis=axis, keepdims=keepdims)
        return reduce(*rest, **kwargs)
    if name == 'np.linalg.norm':
        def norm(ord=None, axis=None, keepdims=False):
            _require(type(keepdims) is bool and (ord is None or (a.ndim == 1 or axis is not None) and ord in (1, 2)))
            return np.linalg.norm(a, ord=ord, axis=None if axis is None else _int(axis), keepdims=keepdims)
        return norm(*rest, **kwargs)
    if fn == 'round':
        def rounded(decimals=0):
            _require(abs(_int(decimals)) <= 16)
            return np.round(a, decimals=int(decimals))
        return rounded(*rest, **kwargs)
    _require(not kwargs)
    if name == 'arr.getitem':
        key, = rest
        return _index(a, key)
    if fn == 'reshape':
        return a.reshape(_shape(rest[0] if len(rest) == 1 else rest, reshape=True))
    if fn == 'transpose':
        axes = rest[0] if len(rest) == 1 and type(rest[0]) in (tuple, list) else rest
        return a.transpose(*map(_int, axes))
    if name == 'arr.item':
        if rest:
            return a.item(*map(_int, rest))
        return a.item()
    _require(not rest)
    if fn in ('where', 'nonzero', 'argwhere'):
        _require(a.ndim * np.count_nonzero(a) <= _LIMIT)
        return np.argwhere(a) if fn == 'argwhere' else np.nonzero(a)
    if name == 'arr.tolist':
        _require(math.prod(max(1, n) for n in a.shape) <= 65536)
        return a.tolist()
    if fn in ('ravel', 'flatten', 'copy', 'abs', 'sqrt'):
        return {'ravel':np.ravel, 'flatten':np.ndarray.flatten, 'copy':np.copy, 'abs':np.abs, 'sqrt':np.sqrt}[fn](a)
    raise ValueError('Unsupported numeric operation')
