"""The parts of PyTorch around the tensors that other packages look into: torch.distributed, torch.compiler, torch.jit,
torch.fx and the like. On one machine and its CPU most answers are short: nothing is distributed, nothing is being compiled
or traced. Those are given. What would really need the thing raises an error that says so."""
import collections
import contextlib
import enum
import functools
import mmap
import os
import sys
import threading
import types

import party.torch as torch

from . import _more, _tensor
from ._tensor import Tensor

_np = torch._np
_module = _more._module


def _no(what):
    def missing(*args, **kwargs):
        raise RuntimeError(f"party.torch does not have {what}")
    return missing


def _as_it_is(fn=None, *args, **kwargs):
    """A decorator that changes nothing, with or without arguments."""
    return fn if callable(fn) else _as_it_is


def _never(*args, **kwargs):
    return False


# ---- distributed: one process ----------------------------------------------------------------------

class _NotHere:
    """A class other packages ask `isinstance` of; nothing here is one."""

    def __init__(self, *args, **kwargs):
        raise RuntimeError(f"party.torch does not have {type(self).__name__}")


def _class(name, doc=None):
    return type(name, (_NotHere,), {"__doc__": doc or "Not in party.torch: nothing is one."})


def _distributed():
    return _module("distributed", is_available=_never, is_initialized=_never, is_nccl_available=_never, is_gloo_available=_never, is_mpi_available=_never,
                   is_torchelastic_launched=_never, get_rank=lambda group=None: 0 if group is None else -1, get_world_size=lambda group=None: 1,
                   init_process_group=_no("torch.distributed"), barrier=_no("torch.distributed"), all_reduce=_no("torch.distributed"),
                   broadcast=_no("torch.distributed"), all_gather=_no("torch.distributed"), ProcessGroup=_class("ProcessGroup"), DeviceMesh=_class("DeviceMesh"))


# ---- compiling and tracing: neither -----------------------------------------------------------------

def _compiler():
    return _module("compiler", is_compiling=_never, is_dynamo_compiling=_never, is_exporting=_never, compile=torch.compile, reset=lambda: None, disable=_as_it_is,
                   allow_in_graph=_as_it_is, assume_constant_result=_as_it_is, substitute_in_graph=lambda *a, **k: _as_it_is, set_stance=lambda *a, **k: contextlib.nullcontext(),
                   cudagraph_mark_step_begin=lambda: None, list_backends=lambda *a, **k: [], wrap_numpy=_as_it_is)


def _jit():
    class ScriptModule(torch.nn.Module):
        """Nothing is one: torch.jit.script gives a module back as it is."""

    return _module("jit", is_tracing=_never, is_scripting=_never, script=lambda obj=None, *a, **k: obj if obj is not None else _as_it_is, script_if_tracing=_as_it_is, ignore=_as_it_is,
                   unused=_as_it_is, export=_as_it_is, interface=_as_it_is, trace=_no("torch.jit.trace"), save=_no("torch.jit.save"), load=_no("torch.jit.load"),
                   ScriptModule=ScriptModule, ScriptFunction=_class("ScriptFunction"), TracerWarning=type("TracerWarning", (Warning,), {}), Final=__import__("typing").Final,
                   annotate=lambda kind, value: value, isinstance=lambda value, kind: isinstance(value, kind), fork=lambda fn, *a, **k: fn(*a, **k), wait=lambda value: value)


def _dynamo():
    said = _module("_dynamo.exc", Unsupported=type("Unsupported", (RuntimeError,), {}), TorchDynamoException=type("TorchDynamoException", (RuntimeError,), {}))
    _module("_dynamo._trace_wrapped_higher_order_op", TransformGetItemToIndex=contextlib.nullcontext)        # (an index may be a tensor here anyway)
    _module("_dynamo.eval_frame", OptimizedModule=_class("OptimizedModule"))
    return _module("_dynamo", is_compiling=_never, is_dynamo_supported=_never, mark_static_address=lambda *a, **k: None, mark_dynamic=lambda *a, **k: None, disable=_as_it_is,
                   assume_constant_result=_as_it_is, allow_in_graph=_as_it_is, graph_break=lambda *a, **k: None, reset=lambda: None, exc=said, OptimizedModule=_class("OptimizedModule"),
                   config=types.SimpleNamespace(suppress_errors=False, cache_size_limit=8))


def _fx():
    kinds = {name: _class(name) for name in ("Proxy", "Graph", "GraphModule", "Node", "Tracer", "Interpreter")}
    return _module("fx", **kinds, wrap=_as_it_is, symbolic_trace=_no("torch.fx"), proxy=_module("fx.proxy", Proxy=kinds["Proxy"]))


# ---- operations by name: torch.library and torch.ops ----------------------------------------------------

class _Op:
    """An operation somebody registered: torch.ops.<space>.<name>, with its gradient if it was given one."""

    def __init__(self, name, fn):
        self.name, self.fn, self.backward, self.setup = name, fn, None, None
        self.default = self

    def __call__(self, *args, **kwargs):
        if self.backward is None or not torch.is_grad_enabled() or not any(isinstance(a, Tensor) and a.requires_grad for a in args):
            with torch.no_grad():
                return self.fn(*args, **kwargs)
        op = self

        class Recorded(torch.autograd.Function):
            @staticmethod
            def forward(ctx, *args):
                out = op.fn(*args, **kwargs)
                if op.setup is not None:
                    op.setup(ctx, args, out)
                return out
            backward = staticmethod(op.backward)
        return Recorded.apply(*args)

    def register_autograd(self, backward, /, *, setup_context=None):
        self.backward, self.setup = backward, setup_context

    def register_fake(self, fn=None, /, **more):
        return _as_it_is if fn is None else fn

    def __repr__(self):
        return f"<{self.name}>"


_OPS = {}


def _ops_named(space):
    return types.SimpleNamespace(**{name.partition("::")[2]: op for name, op in _OPS.items() if name.startswith(space + "::")})


class _Ops(types.ModuleType):
    def __getattr__(self, space):
        if space.startswith("__"):
            raise AttributeError(space)
        return _ops_named(space)


def custom_op(qualname, fn=None, /, *, mutates_args=(), device_types=None, schema=None, tags=None):
    def named(fn):
        _OPS[qualname] = op = _Op(qualname, fn)
        return op
    return named if fn is None else named(fn)


def _library():
    def register_autograd(name, backward, /, *, setup_context=None, **more):
        op = name if isinstance(name, _Op) else _OPS.get(name)
        if op is None:
            raise RuntimeError(f"register_autograd(op): got unexpected type for op: {name!r}")
        op.register_autograd(backward, setup_context=setup_context)

    def register_fake(name, fn=None, /, **more):
        return _as_it_is if fn is None else None
    return _module("library", custom_op=custom_op, register_autograd=register_autograd, register_fake=register_fake, register_kernel=lambda *a, **k: _as_it_is, Library=_class("Library"),
                   CustomOpDef=_Op, opaque_object=_module("library.opaque_object"))


# ---- trees of tensors -------------------------------------------------------------------------------

_LEAF = object()


def tree_flatten(tree, is_leaf=None):
    """(the leaves of nested lists, tuples and dicts, what puts them together again)."""
    if is_leaf is not None and is_leaf(tree):
        return [tree], _LEAF
    if isinstance(tree, dict):
        keys, parts = list(tree), list(tree.values())
        make = functools.partial(_dict_again, type(tree), getattr(tree, "default_factory", None), keys)
    elif isinstance(tree, tuple) and hasattr(tree, "_fields"):
        parts, make = list(tree), lambda values, kind=type(tree): kind(*values)
    elif type(tree) in (list, tuple, collections.deque) or isinstance(tree, torch.Size):
        parts, make = list(tree), type(tree)
    elif type(tree) in _REGISTERED:
        flat, again = _REGISTERED[type(tree)]
        parts, more = flat(tree)
        parts, make = list(parts), lambda values: again(values, more)
    else:
        return [tree], _LEAF
    found = [tree_flatten(part, is_leaf) for part in parts]
    return [leaf for leaves, _ in found for leaf in leaves], (make, [(len(leaves), spec) for leaves, spec in found])


def _dict_again(kind, factory, keys, values):
    pairs = zip(keys, values)
    return kind(factory, pairs) if kind is collections.defaultdict else kind(pairs)


def tree_unflatten(leaves, treespec):
    leaves = list(leaves)
    if treespec is _LEAF:
        return leaves[0]
    make, parts = treespec
    values, at = [], 0
    for count, spec in parts:
        values.append(tree_unflatten(leaves[at:at + count], spec))
        at += count
    return make(values)


def tree_map(func, tree, *rests, is_leaf=None):
    leaves, spec = tree_flatten(tree, is_leaf)
    others = [tree_flatten(rest, is_leaf)[0] for rest in rests]
    return tree_unflatten([func(*group) for group in zip(leaves, *others)], spec)


def tree_map_only(kind, func, tree, is_leaf=None):
    return tree_map(lambda x: func(x) if isinstance(x, kind) else x, tree, is_leaf=is_leaf)


_REGISTERED = {}


def register_pytree_node(cls, flatten_fn, unflatten_fn, **more):
    _REGISTERED[cls] = flatten_fn, unflatten_fn


def _pytree():
    return _module("utils._pytree", tree_flatten=tree_flatten, tree_unflatten=tree_unflatten, tree_map=tree_map, tree_map_only=tree_map_only,
                   tree_leaves=lambda tree, is_leaf=None: tree_flatten(tree, is_leaf)[0], register_pytree_node=register_pytree_node, _register_pytree_node=register_pytree_node,
                   tree_any=lambda pred, tree, is_leaf=None: any(map(pred, tree_flatten(tree, is_leaf)[0])), tree_all=lambda pred, tree, is_leaf=None: all(map(pred, tree_flatten(tree, is_leaf)[0])),
                   SUPPORTED_NODES=_REGISTERED, Context=object, MappingKey=collections.namedtuple("MappingKey", "key"), SequenceKey=collections.namedtuple("SequenceKey", "idx"),
                   _dict_flatten=lambda d: (list(d.values()), list(d)), _dict_unflatten=lambda values, context: dict(zip(context, values)),
                   _dict_flatten_with_keys=lambda d: ([(key, value) for key, value in d.items()], list(d)))


# ---- memory by itself --------------------------------------------------------------------------------

class UntypedStorage:
    """The bytes a tensor lies in."""

    def __init__(self, size=0, *, _array=None):
        self._array = _np.zeros(size, "uint8") if _array is None else _array

    @classmethod
    def from_file(cls, filename, shared=False, nbytes=0):
        """The bytes of a file, read when they are looked at."""
        with open(filename, "r+b" if shared else "rb") as f:
            seen = mmap.mmap(f.fileno(), nbytes, access=mmap.ACCESS_WRITE if shared else mmap.ACCESS_COPY)
        return cls(_array=_np.asarray(memoryview(seen)))

    def fill_(self, value):
        self._array[...] = value
        return self

    def _storage_bytes(self):
        return self._array

    def nbytes(self):
        return self._array.nbytes

    size = __len__ = nbytes

    def data_ptr(self):
        return _np._f_address(self._array)

    def __getitem__(self, i):
        return UntypedStorage(_array=self._array[i]) if isinstance(i, slice) else int(self._array[i])

    def tolist(self):
        return self._array.tolist()

    def clone(self):
        return UntypedStorage(_array=self._array.copy())

    def untyped(self):
        return self

    device = torch.device("cpu")
    is_cuda = is_sparse = False


def _storage_of(self):
    a = self._a
    root = a
    while isinstance(root.base, _np.ndarray):
        root = root.base
    flat = root if _np._f_in_order(root) else root.reshape(-1)
    return UntypedStorage(_array=flat.reshape(-1).view("uint8"))


# ---- the rest of the shell ------------------------------------------------------------------------------

class SDPBackend(enum.Enum):
    ERROR, MATH, FLASH_ATTENTION, EFFICIENT_ATTENTION, CUDNN_ATTENTION, OVERRIDEABLE = -1, 0, 1, 2, 3, 4


def _seen_by_packages():
    """The modules and names that packages import from below torch."""
    modules = sys.modules["party.torch.nn.modules"]
    from .nn import _modules
    module = _module("nn.modules.module", Module=torch.nn.Module, _addindent=getattr(_modules, "_addindent", None), register_module_forward_hook=_no("global module hooks"),
                     register_module_forward_pre_hook=_no("global module hooks"), _IncompatibleKeys=getattr(_modules, "_IncompatibleKeys", tuple))
    modules.module, torch.nn.modules = module, modules
    module._EXTRA_STATE_KEY_SUFFIX = _modules._EXTRA_STATE
    for name, names in {"linear": "Linear Identity Bilinear LazyLinear NonDynamicallyQuantizableLinear", "activation": "ReLU GELU SiLU Tanh Sigmoid Softmax MultiheadAttention",
                        "normalization": "LayerNorm GroupNorm RMSNorm LocalResponseNorm", "batchnorm": "BatchNorm1d BatchNorm2d BatchNorm3d _BatchNorm SyncBatchNorm",
                        "conv": "Conv1d Conv2d Conv3d ConvTranspose1d ConvTranspose2d ConvTranspose3d _ConvNd", "container": "Sequential ModuleList ModuleDict ParameterList ParameterDict",
                        "dropout": "Dropout Dropout1d Dropout2d Dropout3d AlphaDropout", "sparse": "Embedding EmbeddingBag", "loss": "CrossEntropyLoss MSELoss BCELoss BCEWithLogitsLoss NLLLoss L1Loss _Loss",
                        "rnn": "RNN LSTM GRU RNNBase LSTMCell GRUCell RNNCell", "pooling": "MaxPool1d MaxPool2d AvgPool1d AvgPool2d AdaptiveAvgPool1d AdaptiveAvgPool2d", "utils": "_pair _single _triple _ntuple"}.items():
        setattr(modules, name, _module("nn.modules." + name, **{n: getattr(_modules, n) for n in names.split() if hasattr(_modules, n)}))
    lazy = {n: getattr(_modules, n) for n in ("UninitializedParameter", "UninitializedBuffer", "UninitializedTensorMixin", "is_lazy") if hasattr(_modules, n)}
    torch.nn.parameter = _module("nn.parameter", Parameter=torch.nn.Parameter, Buffer=torch.nn.Buffer, **lazy)

    @contextlib.contextmanager
    def sdpa_kernel(backends, set_priority=False):
        yield

    flex = _module("nn.attention.flex_attention", _DEFAULT_SPARSE_BLOCK_SIZE=128, BlockMask=_class("BlockMask"), AuxRequest=_class("AuxRequest"), flex_attention=_no("flex_attention"),
                   create_block_mask=_no("flex_attention"))
    torch.nn.attention = _module("nn.attention", SDPBackend=SDPBackend, sdpa_kernel=sdpa_kernel, flex_attention=flex)


class _NotOurs:
    """torch.cuda, torch.xpu ...: a kind of machine this is not."""

    def __init__(self, name):
        self.__name__ = f"party.torch.{name}"
        self._what = name

    is_available = is_built = is_initialized = is_bf16_supported = is_macos_or_newer = staticmethod(_never)

    def device_count(self):
        return 0

    def manual_seed(self, seed=None):
        pass

    manual_seed_all = manual_seed
    empty_cache = synchronize = reset_peak_memory_stats = staticmethod(lambda *a, **k: None)
    Stream = StreamContext = Event = FloatTensor = property(lambda self: _class("Stream"))

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if name in ("amp", "comm", "matmul"):
            return _NotOurs(f"{self._what}.{name}")
        if name.startswith("allow_tf32"):
            return False
        raise AttributeError(f"party.torch computes on the CPU only; it has no torch.{self._what}.{name}")


def _raise(error):
    raise error


def install():
    for name, size in [(f"float8_{kind}", 1) for kind in ("e4m3fn", "e4m3fnuz", "e5m2", "e5m2fnuz", "e8m0fnu")] + [("float4_e2m1fn_x2", 1)] + [
            (f"{sign}int{n}", 1) for sign in ("", "u") for n in range(1, 8)] + [(f"bits{n}", 1) for n in ("1x8", "2x4", "4x2", "8")] + [("bits16", 2), ("qint8", 1), ("quint8", 1), ("qint32", 4)]:
        if not hasattr(torch, name):
            setattr(torch, name, _tensor._AbsentDtype(name, 2 if name.startswith("float") else 1, size))     # they have names; a tensor of one is an error
    torch.distributed, torch.compiler, torch.jit, torch._dynamo, torch.fx = _distributed(), _compiler(), _jit(), _dynamo(), _fx()
    torch.utils._pytree = _pytree()
    torch.UntypedStorage, Tensor.untyped_storage = UntypedStorage, _storage_of
    Tensor.is_meta = property(_tensor._is_meta)
    torch.storage = _module("storage", UntypedStorage=UntypedStorage)
    for name in ("cuda", "xpu", "mps", "npu", "mtia", "hpu"):
        if name != "cuda" or not hasattr(torch.cuda, "amp"):
            setattr(torch, name, _NotOurs(name)) if name in ("xpu", "mps") else None
    torch.serialization = _module("serialization", add_safe_globals=lambda names: None, safe_globals=lambda names: contextlib.nullcontext(), load=torch.load, save=torch.save)
    torch.multiprocessing = _module("multiprocessing", **{n: getattr(__import__("multiprocessing"), n) for n in ("Process", "Queue", "Pool", "get_context", "cpu_count", "Lock")},
                                    set_sharing_strategy=lambda name: None, get_sharing_strategy=lambda: "file_system", get_all_sharing_strategies=lambda: {"file_system"})
    torch.overrides = _module("overrides", TorchFunctionMode=type("TorchFunctionMode", (), {"__enter__": lambda self: self, "__exit__": lambda self, *e: None}), has_torch_function=_never,
                              is_tensor_like=lambda x: isinstance(x, Tensor), handle_torch_function=_no("__torch_function__"), get_default_nowrap_functions=lambda: set())
    torch.profiler = _module("profiler", record_function=lambda name, *a: contextlib.nullcontext(), profile=_no("torch.profiler"), ProfilerActivity=enum.Enum("ProfilerActivity", "CPU CUDA"),
                             schedule=_no("torch.profiler"))
    torch.types = _module("types", Device=object, Number=(int, float, bool), _size=torch.Size, _int=int, _float=float, _bool=bool, _dtype=torch.dtype, _device=torch.device)
    torch.export = _module("export", export=_no("torch.export"), ExportedProgram=_class("ExportedProgram"), Dim=_class("Dim"))
    torch.onnx = _module("onnx", export=_no("torch.onnx"), is_in_onnx_export=_never)
    torch.library, torch.ops = _library(), _Ops("party.torch.ops")
    sys.modules["party.torch.ops"] = torch.ops
    torch.hub = _module("hub", get_dir=lambda: os.path.expanduser("~/.cache/torch/hub"), load=_no("torch.hub"), load_state_dict_from_url=_no("torch.hub"), download_url_to_file=_no("torch.hub"))
    torch.accelerator = _module("accelerator", current_accelerator=lambda check_available=False: None, is_available=_never, device_count=lambda: 0, synchronize=lambda *a: None,
                                empty_cache=lambda: None, current_device_index=_no("an accelerator"))
    torch.autograd.graph = _module("autograd.graph", save_on_cpu=lambda *a, **k: contextlib.nullcontext(), Node=_tensor._Node, saved_tensors_hooks=_no("hooks on what a graph keeps"),
                                   disable_saved_tensors_hooks=lambda *a: contextlib.nullcontext())         # (what a graph keeps is on the CPU already)
    names = ("Distribution Normal StudentT NegativeBinomial Independent TransformedDistribution AffineTransform Categorical Bernoulli Uniform Beta Gamma Dirichlet Exponential "
             "Laplace MultivariateNormal Multinomial OneHotCategorical Poisson Transform kl_divergence").split()
    torch.distributions = _module("distributions", **{name: _class(name, "Not in party.torch yet.") for name in names}, constraints=_module("distributions.constraints"))
    torch.distributions.constraints.__getattr__ = lambda name: None if not name.startswith("__") else _raise(AttributeError(name))
    _seen_by_packages()
    local = threading.local()
    torch._thread_local = local
