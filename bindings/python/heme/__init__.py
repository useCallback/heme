"""Heme for Python: a ctypes binding over the C ABI in capi/.

Set HEME_LIB to the shared library if it is not in the repository's build/.
NumPy is not needed; float data is returned as ``array.array("f")``.
"""

import ctypes as C
import json
import os
import sys
from array import array

__all__ = ["HemeError", "Model", "Session", "Tokenizer", "Embedder", "Tensors", "finetune"]

ABI_VERSION = 1
_NAME = {"win32": "heme_c.dll", "darwin": "libheme_c.dylib"}.get(sys.platform, "libheme_c.so")


class HemeError(Exception):
    pass


class _Sampling(C.Structure):
    _fields_ = [("temperature", C.c_float), ("top_p", C.c_float), ("min_p", C.c_float),
                ("repetition_penalty", C.c_float), ("top_k", C.c_uint64)]


class _Finetune(C.Structure):
    _fields_ = [("steps", C.c_uint64), ("batch_size", C.c_uint64), ("lora_rank", C.c_uint64),
                ("seed", C.c_uint64), ("learning_rate", C.c_float)]


_H, _U32, _SIZE, _I32 = C.c_uint64, C.c_uint32, C.c_size_t, C.c_int32
_STR = (C.c_char_p, _SIZE)  # UTF-8 pointer and length
_IDS = (C.POINTER(C.c_uint64), _SIZE)
_FLOATS = (C.POINTER(C.c_float), _SIZE)
_ERR = (C.c_char_p, _SIZE)
_PU64 = C.POINTER(C.c_uint64)

_SIGNATURES = {
    "abi_version": (_U32, []),
    "buffer_info": (_I32, [_H, C.POINTER(_U32), _PU64]),
    "buffer_read_bytes": (_I32, [_H, C.c_void_p, _SIZE]),
    "buffer_read_ids": (_I32, [_H, *_IDS]),
    "buffer_read_floats": (_I32, [_H, *_FLOATS]),
    "buffer_free": (_I32, [_H]),
    "tokenizer_load": (_H, [*_STR, *_ERR]),
    "tokenizer_encode": (_H, [_H, *_STR, _U32, *_ERR]),
    "tokenizer_decode": (_H, [_H, *_IDS, _U32, *_ERR]),
    "tokenizer_free": (_I32, [_H]),
    "model_load": (_H, [*_STR, _U32, *_ERR]),
    "model_free": (_I32, [_H]),
    "model_info": (_I32, [_H, _PU64, _PU64, _PU64, _PU64]),
    "model_encode": (_H, [_H, *_STR, _U32, *_ERR]),
    "model_decode": (_H, [_H, *_IDS, _U32, *_ERR]),
    "chat_render": (_H, [_H, *_STR, _U32, *_ERR]),
    "logits": (_H, [_H, *_IDS, _U32, *_ERR]),
    "session_new": (_H, [_H, *_IDS, C.c_uint64, *_ERR]),
    "session_generate": (_H, [_H, C.c_uint64, C.POINTER(_Sampling), _U32, C.POINTER(_U32), *_ERR]),
    "session_free": (_I32, [_H]),
    "generate_text": (_H, [_H, *_STR, C.c_uint64, C.POINTER(_Sampling), C.c_uint64, *_ERR]),
    "embedder_load": (_H, [*_STR, *_ERR]),
    "embed": (_H, [_H, *_STR, _U32, *_ERR]),
    "embedder_free": (_I32, [_H]),
    "tensors_load": (_H, [*_STR, *_ERR]),
    "tensors_new": (_H, []),
    "tensors_count": (_I32, [_H, _PU64]),
    "tensors_name": (_H, [_H, C.c_uint64, *_ERR]),
    "tensors_shape": (_H, [_H, C.c_uint64, *_ERR]),
    "tensors_data": (_H, [_H, C.c_uint64, *_ERR]),
    "tensors_add": (_I32, [_H, *_STR, *_IDS, *_FLOATS, *_ERR]),
    "tensors_save": (_I32, [_H, *_STR, *_ERR]),
    "tensors_free": (_I32, [_H]),
    "finetune": (_I32, [*_STR, *_STR, *_STR, C.POINTER(_Finetune), C.POINTER(C.c_float), *_ERR]),
}

_lib = None


def _library():
    global _lib
    if _lib is not None:
        return _lib
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.environ.get("HEME_LIB")
    if not path:
        for folder in (here, os.path.join(here, "..", "..", "..", "build")):
            candidate = os.path.abspath(os.path.join(folder, _NAME))
            if os.path.exists(candidate):
                path = candidate
                break
    if not path:
        raise HemeError(f"{_NAME} not found; build it (docs/bindings.md) or set HEME_LIB")
    lib = C.CDLL(path)
    for name, (result, arguments) in _SIGNATURES.items():
        function = getattr(lib, "heme_" + name)
        function.restype, function.argtypes = result, arguments
    lib.blood_last_trap_msg.restype = C.c_char_p
    lib.blood_last_trap_code.restype = _I32
    if lib.heme_abi_version() != ABI_VERSION:
        raise HemeError("the library has a different ABI version than this binding")
    _lib = lib
    return lib


def _trap_message(lib):
    if lib.blood_last_trap_code() == 0:
        return "the call failed"
    return "internal trap: " + (lib.blood_last_trap_msg() or b"?").decode("utf-8", "replace")


def _call(name, *args):
    """Calls a function that takes an error buffer; raises on 0."""
    lib = _library()
    error = C.create_string_buffer(1024)
    result = getattr(lib, "heme_" + name)(*args, error, len(error))
    if not result:
        raise HemeError(error.value.decode("utf-8", "replace") or _trap_message(lib))
    return result


def _check(name, *args):
    """Calls a status function without an error buffer."""
    lib = _library()
    if not getattr(lib, "heme_" + name)(*args):
        raise HemeError(f"heme_{name}: " + _trap_message(lib))


def _str(text):
    data = os.fsencode(text) if isinstance(text, os.PathLike) else text.encode("utf-8")
    return data, len(data)


def _u64(values):
    values = list(values)
    if any(not 0 <= v < 2**64 for v in values):
        raise HemeError("ids and sizes must be non-negative integers")
    return (C.c_uint64 * len(values))(*values), len(values)


def _uint(value):
    """ctypes would silently wrap a negative number into a huge one."""
    if not 0 <= value < 2**64:
        raise HemeError(f"expected a non-negative 64-bit integer, not {value}")
    return value


def _take(buffer):
    """Reads a result buffer and frees it: bytes, list of int, or array('f')."""
    lib = _library()
    try:
        kind, length = _U32(), C.c_uint64()
        _check("buffer_info", buffer, C.byref(kind), C.byref(length))
        n = length.value
        if kind.value == 1:
            out = C.create_string_buffer(n)
            _check("buffer_read_bytes", buffer, out, n)
            return out.raw[:n]
        if kind.value == 2:
            ids = (C.c_uint64 * n)()
            _check("buffer_read_ids", buffer, ids, n)
            return list(ids)
        floats = array("f", bytes(4 * n))
        pointer = (C.c_float * n).from_buffer(floats)
        _check("buffer_read_floats", buffer, pointer, n)
        del pointer
        return floats
    finally:
        lib.heme_buffer_free(buffer)


def _text(buffer):
    return _take(buffer).decode("utf-8", "replace")


def _sampling(temperature, top_k, top_p, min_p, repetition_penalty):
    return _Sampling(temperature, top_p, min_p, repetition_penalty, _uint(top_k))


class _Handle:
    _free = None

    def __init__(self, handle):
        self._h = handle

    @property
    def handle(self):
        if not self._h:
            raise HemeError(f"this {type(self).__name__} is closed")
        return self._h

    def close(self):
        if getattr(self, "_h", 0):
            getattr(_library(), self._free)(self._h)
            self._h = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:  # interpreter shutdown
            pass


class Tokenizer(_Handle):
    """A Hugging Face tokenizer.json."""

    _free = "heme_tokenizer_free"

    def __init__(self, path):
        super().__init__(_call("tokenizer_load", *_str(path)))

    def encode(self, text, add_special=True):
        return _take(_call("tokenizer_encode", self.handle, *_str(text), int(add_special)))

    def decode(self, ids, skip_special=True):
        return _text(_call("tokenizer_decode", self.handle, *_u64(ids), int(skip_special)))


class Model(_Handle):
    """A causal language model: a model directory or a .gguf file."""

    _free = "heme_model_free"

    def __init__(self, path, int8=False):
        super().__init__(_call("model_load", *_str(path), int(int8)))

    @property
    def info(self):
        values = [C.c_uint64() for _ in range(4)]
        _check("model_info", self.handle, *[C.byref(v) for v in values])
        return dict(zip(("vocab", "context", "width", "layers"), (v.value for v in values)))

    def encode(self, text, add_special=True):
        return _take(_call("model_encode", self.handle, *_str(text), int(add_special)))

    def decode(self, ids, skip_special=True):
        return _text(_call("model_decode", self.handle, *_u64(ids), int(skip_special)))

    def chat_prompt(self, messages, add_generation_prompt=True):
        """The model's chat template applied to [{"role", "content"}, ...]."""
        return _text(_call("chat_render", self.handle, *_str(json.dumps(messages)), int(add_generation_prompt)))

    def logits(self, ids, all_positions=False):
        """Flat array: vocab values, or len(ids) * vocab with all_positions."""
        return _take(_call("logits", self.handle, *_u64(ids), int(all_positions)))

    def session(self, ids, seed=0):
        return Session(self, ids, seed)

    def generate(self, prompt, max_tokens=100, *, temperature=0.0, top_k=0, top_p=1.0, min_p=0.0,
                 repetition_penalty=1.0, seed=0):
        """The continuation of a text prompt."""
        options = _sampling(temperature, top_k, top_p, min_p, repetition_penalty)
        return _text(_call("generate_text", self.handle, *_str(prompt), _uint(max_tokens), C.byref(options),
                            _uint(seed)))


class Session(_Handle):
    """A sequence with its KV cache, for streaming and multi-turn use."""

    _free = "heme_session_free"

    def __init__(self, model, ids, seed=0):
        self.model = model  # keeps the model alive
        self.stopped = False
        super().__init__(_call("session_new", model.handle, *_u64(ids), _uint(seed)))

    def generate(self, max_tokens, *, temperature=0.0, top_k=0, top_p=1.0, min_p=0.0, repetition_penalty=1.0,
                 speculate=False):
        """The new token ids; sets .stopped after a stop token."""
        options = _sampling(temperature, top_k, top_p, min_p, repetition_penalty)
        stopped = _U32()
        buffer = _call("session_generate", self.handle, _uint(max_tokens), C.byref(options), int(speculate),
                       C.byref(stopped))
        self.stopped = bool(stopped.value)
        return _take(buffer)


class Embedder(_Handle):
    """A BERT encoder directory."""

    _free = "heme_embedder_free"
    _POOLING = {"mean": 0, "first": 1, "pooler": 2}

    def __init__(self, path):
        super().__init__(_call("embedder_load", *_str(path)))

    def embed(self, text, pooling="mean"):
        return _take(_call("embed", self.handle, *_str(text), self._POOLING[pooling]))


class Tensors(_Handle):
    """Named f32 tensors. Tensors() is empty; Tensors(path) reads weights."""

    _free = "heme_tensors_free"

    def __init__(self, path=None):
        if path is None:
            handle = _library().heme_tensors_new()
            if not handle:
                raise HemeError(_trap_message(_library()))
        else:
            handle = _call("tensors_load", *_str(path))
        super().__init__(handle)

    def __len__(self):
        count = C.c_uint64()
        _check("tensors_count", self.handle, C.byref(count))
        return count.value

    def names(self):
        return [_text(_call("tensors_name", self.handle, i)) for i in range(len(self))]

    def __getitem__(self, name):
        """(shape, array('f')) in row-major order; a copy."""
        names = self.names()
        if name not in names:
            raise KeyError(name)
        i = names.index(name)
        shape = _take(_call("tensors_shape", self.handle, i))
        return shape, _take(_call("tensors_data", self.handle, i))

    def add(self, name, shape, data):
        data = array("f", data)
        values = (C.c_float * len(data)).from_buffer(data) if data else None
        _call("tensors_add", self.handle, *_str(name), *_u64(shape), values, len(data))

    def save(self, path):
        _call("tensors_save", self.handle, *_str(path))


def finetune(model_dir, data_path, out_dir, *, steps=100, batch_size=4, learning_rate=5e-5, lora_rank=0, seed=0):
    """Trains a copy of a model on a text or .jsonl file; returns the last loss."""
    options = _Finetune(_uint(steps), _uint(batch_size), _uint(lora_rank), _uint(seed), learning_rate)
    loss = C.c_float()
    _call("finetune", *_str(model_dir), *_str(data_path), *_str(out_dir), C.byref(options), C.byref(loss))
    return loss.value
