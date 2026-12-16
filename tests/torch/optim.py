#!/usr/bin/env python3
"""party.torch's optimizers, learning-rate schedulers and data loading against PyTorch's.

The three files are loaded on real PyTorch tensors, so what is compared is the
formulas and their order: weights after every step, rates after every epoch and
batches must be the same bytes. Run with a Python that has PyTorch:

    PARTY_TORCH_ON=torch path/to/python tests/torch/optim.py
"""
import collections
import collections.abc
import copy
import importlib
import importlib.machinery
import math
import os
import pickle
import random
import sys
import types
import warnings

os.environ["PARTY_TORCH_ON"] = "torch"
warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import torch
import torch.utils.data as real_data

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
package = types.ModuleType("mine")          # party/torch without its __init__, which would bring in its own tensors
package.__path__ = [os.path.join(HERE, "party", "torch")]
sys.modules["mine"] = package
optim, sched, data = (importlib.import_module("mine." + name) for name in ("_optim", "_lr_scheduler", "_data"))

# PyTorch gives a worker this many seconds to end before it stops it; with this Python every worker uses all of them.
real_data._utils.MP_STATUS_CHECK_INTERVAL = 0.2

tally = collections.OrderedDict()


def check(name, ok, detail=""):
    good = tally.setdefault(name, [0, 0])
    good[0] += bool(ok)
    good[1] += 1
    if not ok and good[1] - good[0] <= 5:
        print(f"FAIL {name}: {detail}")


def same(a, b):
    """The same value all the way down: tensors by dtype, shape and bytes, floats by bits."""
    if torch.is_tensor(a) or torch.is_tensor(b):
        return (torch.is_tensor(a) and torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape
                and torch.equal(a.detach().reshape(-1).contiguous().view(torch.uint8), b.detach().reshape(-1).contiguous().view(torch.uint8)))
    if type(a) is not type(b) and not (isinstance(a, dict) and isinstance(b, dict)):
        return False
    if isinstance(a, collections.abc.Mapping):
        return list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple, collections.deque)):
        return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, float):
        return a == b and math.copysign(1, a) == math.copysign(1, b) or a != a and b != b
    return a == b


def outcome(make):
    """What a call gives, or the class of what it raises."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            result = make()
        except Exception as error:
            result = type(error)
    return result, [w.category for w in seen]


def both_raise(name, calls):
    for what, call in calls.items():
        (real, _), (ours, _) = outcome(lambda: call(True)), outcome(lambda: call(False))
        check(name, isinstance(real, type) and issubclass(real, Exception) and ours is real, f"{what}: PyTorch {real}, here {ours}")


# ---- problems to optimize -----------------------------------------------------------------

def quadratic(dtype):
    g = torch.Generator().manual_seed(1)
    start = [torch.randn(5, 7, dtype=dtype, generator=g), torch.randn(37, dtype=dtype, generator=g), torch.randn((), dtype=dtype, generator=g)]
    scale = torch.rand(37, dtype=dtype, generator=g) + 0.1
    return start, lambda p: (p[0] * p[0]).sum() * 0.5 + (scale * (p[1] - 0.3) ** 2).sum() + (p[2] - 2) ** 2


def network(dtype):
    g = torch.Generator().manual_seed(2)
    x, y = torch.randn(20, 6, dtype=dtype, generator=g), torch.randn(20, 3, dtype=dtype, generator=g)
    start = [torch.randn(6, 11, dtype=dtype, generator=g) * 0.4, torch.zeros(11, dtype=dtype), torch.randn(11, 3, dtype=dtype, generator=g) * 0.4,
             torch.zeros(3, dtype=dtype)]
    return start, lambda p: (((x @ p[0] + p[1]).tanh() @ p[2] + p[3] - y) ** 2).mean()


def odd_shapes(dtype):
    g = torch.Generator().manual_seed(3)
    start = [torch.randn(2, 3, 4, 5, dtype=dtype, generator=g), torch.zeros(0, 3, dtype=dtype), torch.randn(4, dtype=dtype, generator=g),
             torch.randn(3, 1, 9, dtype=dtype, generator=g)]
    return start, lambda p: p[0].sin().sum() + (p[1] ** 2).sum() + (p[3] ** 4).sum()         # p[2] never gets a gradient


def odd_shapes_filled(dtype):
    """The same without the empty tensor, which PyTorch's Adafactor divides by zero on."""
    start, loss_of = odd_shapes(dtype)
    return [start[0], torch.ones(1, 3, dtype=dtype), *start[2:]], loss_of


def matrices(dtype):
    g = torch.Generator().manual_seed(4)
    start = [torch.randn(9, 4, dtype=dtype, generator=g), torch.randn(3, 12, dtype=dtype, generator=g), torch.randn(5, 5, dtype=dtype, generator=g)]
    return start, lambda p: sum(((q - 0.5) ** 2).mean() for q in p)


def run(module, name, options, problem, dtype, steps=25, between=None, groups=None):
    """The weights after every step, the losses, and the state at the end."""
    start, loss_of = problem(dtype)
    params = [torch.nn.Parameter(p.clone()) for p in start]
    optimizer = getattr(module, name)(groups(params) if groups else params, **copy.deepcopy(options))
    trail = []

    def closure():
        optimizer.zero_grad()
        loss = loss_of(params)
        loss.backward()
        return loss

    for i in range(steps):
        trail.append(optimizer.step(closure).detach().clone())
        trail += [p.detach().clone() for p in params]
        if between:
            optimizer = between(i, optimizer, params) or optimizer
    return trail, optimizer.state_dict()


OPTIONS = {
    "SGD": [{}, {"momentum": 0.9}, {"momentum": 0.9, "dampening": 0.3, "weight_decay": 0.01}, {"momentum": 0.8, "nesterov": True, "weight_decay": 0.1},
            {"weight_decay": 0.05, "lr": 0.1}, {"momentum": 0.5, "lr": torch.tensor(0.01)}, {"lr": torch.tensor([0.01], dtype=torch.float64)}],
    "Adam": [{}, {"amsgrad": True, "lr": 0.05}, {"weight_decay": 0.1}, {"betas": (0.8, 0.95), "eps": 1e-6, "lr": 0.03}, {"lr": torch.tensor(0.01)},
             {"decoupled_weight_decay": True, "weight_decay": 0.1}, {"betas": (torch.tensor(0.9), torch.tensor(0.99)), "lr": torch.tensor([0.01])},
             {"decoupled_weight_decay": True, "weight_decay": 0.1, "lr": torch.tensor(0.01)}],
    "AdamW": [{}, {"amsgrad": True, "weight_decay": 0.2}, {"lr": 0.03, "weight_decay": 0}, {"lr": torch.tensor(0.02)}],
    "Adamax": [{}, {"weight_decay": 0.1, "lr": 0.02}, {"betas": (0.7, 0.9), "eps": 1e-4}, {"lr": torch.tensor(0.01)}],
    "NAdam": [{}, {"weight_decay": 0.1, "lr": 0.02}, {"weight_decay": 0.1, "decoupled_weight_decay": True}, {"momentum_decay": 0.1, "betas": (0.8, 0.9)},
              {"lr": torch.tensor(0.01)}],
    "RAdam": [{}, {"weight_decay": 0.1, "lr": 0.02}, {"weight_decay": 0.1, "decoupled_weight_decay": True}, {"betas": (0.8, 0.9), "eps": 1e-5},
              {"lr": torch.tensor(0.01)}],
    "Adagrad": [{}, {"lr_decay": 0.1, "weight_decay": 0.01}, {"initial_accumulator_value": 0.5, "eps": 1e-6, "lr": 0.1}, {"lr": torch.tensor(0.03)}],
    "Adadelta": [{}, {"rho": 0.5, "weight_decay": 0.1}, {"lr": 0.3, "eps": 1e-4}, {"lr": torch.tensor(0.5)}],
    "RMSprop": [{}, {"centered": True}, {"momentum": 0.9, "lr": 0.003}, {"momentum": 0.5, "centered": True, "weight_decay": 0.1, "alpha": 0.9}, {"lr": torch.tensor(0.02)}],
    "Rprop": [{}, {"lr": 0.1, "etas": (0.4, 1.5)}, {"step_sizes": (1e-3, 0.05)}, {"lr": torch.tensor(0.02)}],
    "ASGD": [{}, {"lambd": 0.1, "alpha": 0.5, "t0": 5}, {"t0": 0, "weight_decay": 0.1, "lr": 0.05}, {"lr": torch.tensor(0.02), "t0": 3}],
    "Adafactor": [{}, {"weight_decay": 0.1, "lr": 0.05}, {"eps": (1e-10, 1e-2), "d": 2.0, "beta2_decay": -0.5}, {"lr": torch.tensor(0.02)}],
    "LBFGS": [{}, {"lr": 0.3, "max_iter": 4}, {"line_search_fn": "strong_wolfe"}, {"line_search_fn": "strong_wolfe", "max_iter": 5, "history_size": 3},
              {"history_size": 2, "max_iter": 7, "max_eval": 5}, {"line_search_fn": "strong_wolfe", "lr": 30.0, "max_iter": 3}, {"lr": torch.tensor(0.5)},
              {"line_search_fn": "strong_wolfe", "tolerance_change": 1e-3, "max_eval": 3}],
    "Muon": [{}, {"nesterov": False, "weight_decay": 0}, {"adjust_lr_fn": "match_rms_adamw", "lr": 0.02}, {"adjust_lr_fn": "spectral_unclamped", "momentum": 0.5},
             {"lr": torch.tensor(0.01), "ns_steps": 3, "adjust_lr_fn": "original"}],
}


def optimizers():
    for name, choices in OPTIONS.items():
        problems = [matrices] if name == "Muon" else [quadratic, network, odd_shapes_filled if name == "Adafactor" else odd_shapes]
        choices = choices + ([] if name == "Muon" else [{"maximize": True, "lr": 1e-3}])
        for dtype in (torch.float32, torch.float64):
            for problem in problems:
                for options in choices:
                    real, real_state = run(torch.optim, name, options, problem, dtype)
                    ours, our_state = run(optim, name, options, problem, dtype)
                    wrong = sum(not same(a, b) for a, b in zip(real, ours))
                    check(name, len(real) == len(ours) and not wrong, f"{options} {problem.__name__} {dtype}: {wrong} of {len(real)} differ")
                    check(name + " state_dict", same(real_state["param_groups"], our_state["param_groups"]) and same(real_state["state"], our_state["state"])
                          if name != "LBFGS" else same_lbfgs(real_state, our_state), f"{options} {problem.__name__} {dtype}")
        everything_around(name, problems[0])


def same_lbfgs(a, b):
    """LBFGS's state, in whatever order its entries were made."""
    (a_state,), (b_state,) = a["state"].values(), b["state"].values()
    return same(a["param_groups"], b["param_groups"]) and same(dict(sorted(a_state.items())), dict(sorted(b_state.items())))


def everything_around(name, problem):
    """Saving, loading, copying, groups, gradients and text for one optimizer."""
    module_of = {True: torch.optim, False: optim}

    # saved halfway and loaded into a new one, also across the two implementations; and pickled
    def swap(maker, how):
        def between(i, optimizer, params):
            if i != 4:
                return None
            if how == "load":
                new = getattr(maker, name)(params)
                new.load_state_dict(copy.deepcopy(optimizer.state_dict()))
                return new
            kept = pickle.loads(pickle.dumps(optimizer))
            for old, new in zip(optimizer.param_groups, kept.param_groups):
                for p, q in zip(old["params"], new["params"]):
                    if not same(p, q):
                        raise AssertionError("pickling changed a parameter")
            new = getattr(maker, name)(params)
            new.load_state_dict(kept.state_dict())
            return new
        return between

    plain, _ = run(torch.optim, name, {}, problem, torch.float64, steps=10, between=swap(torch.optim, "load"))
    for first, second, how in ((optim, optim, "load"), (torch.optim, optim, "load"), (optim, torch.optim, "load"), (optim, optim, "pickle")):
        ours, _ = run(first, name, {}, problem, torch.float64, steps=10, between=swap(second, how))
        check(name + " save and load", same(plain, ours), f"{how} {first.__name__} to {second.__name__}")

    # two groups with their own options, and names
    if name != "LBFGS":
        groups = lambda params: [{"params": params[:1], "lr": 0.02}, {"params": iter(params[1:])}]
        real, ours = (run(m, name, {"lr": 0.003}, problem, torch.float32, steps=6, groups=groups) for m in (torch.optim, optim))
        check(name + " groups", same(real, ours), "two groups")
    real, ours = (run(m, name, {}, problem, torch.float32, steps=3, groups=lambda ps: [(f"p{i}", p) for i, p in enumerate(ps)]) for m in (torch.optim, optim))
    check(name + " groups", same(real[0], ours[0]) and same(real[1]["param_groups"], ours[1]["param_groups"]), "named parameters")

    # text, defaults, and the arguments of the constructor
    for options in ({}, {"lr": 0.5}):
        real, ours = (getattr(m, name)([torch.ones(2, 2, requires_grad=True)], **options) for m in (torch.optim, optim))
        check(name + " repr", repr(real) == repr(ours) and real.defaults == ours.defaults, f"{ours!r}")
    import inspect
    real, ours = (inspect.signature(getattr(m, name).__init__).parameters for m in (torch.optim, optim))
    check(name + " signature", [(p.name, p.default, p.kind) for p in real.values()] == [(p.name, p.default, p.kind) for p in ours.values()], "")

    # options that only choose a route change nothing
    accepted = [k for k in ("foreach", "fused", "capturable", "differentiable") if k in ours]
    for flag in accepted:
        ours_flagged, _ = run(optim, name, {flag: True}, problem, torch.float32, steps=5)
        check(name + " route flags", same(ours_flagged, run(torch.optim, name, {}, problem, torch.float32, steps=5)[0]), flag)

    # no gradient: nothing moves and no state appears
    for m in (torch.optim, optim):
        p = torch.ones(2, 2, requires_grad=True)
        opt = getattr(m, name)([p])
        if name != "LBFGS":
            opt.step()
            module_of[m is torch.optim] = (same(p, torch.ones(2, 2)), len(opt.state))
    check(name + " no gradient", name == "LBFGS" or module_of[True] == module_of[False], module_of)

    p = lambda: [torch.ones(2, 2, requires_grad=True)]
    bad = {"lr": -1.0, "eps": -1.0, "weight_decay": -1.0, "betas": (1.0, 0.9), "alpha": -1.0, "rho": 2.0, "etas": (1.2, 0.5), "momentum": -1.0, "lambd": -1.0,
           "lr_decay": -1.0, "initial_accumulator_value": -1.0, "momentum_decay": -1.0, "beta2_decay": 1.0, "d": 0.5, "adjust_lr_fn": "no"}
    bad = {k: v for k, v in bad.items() if k in ours and not (name in ("Adafactor", "Muon") and k == "eps")}
    both_raise(name + " bad input", {f"{k}={v}": (lambda real, k=k, v=v: getattr(torch.optim if real else optim, name)(p(), **{k: v})) for k, v in bad.items()})
    both_raise(name + " bad input", {"no parameters": lambda real: getattr(torch.optim if real else optim, name)([]),
                                     "a tensor": lambda real: getattr(torch.optim if real else optim, name)(p()[0]),
                                     "two-element lr": lambda real: getattr(torch.optim if real else optim, name)(p(), lr=torch.ones(2))})


def base_class():
    from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook, required as real_required
    name = "Optimizer"
    p = lambda: torch.ones(3, requires_grad=True)
    q = p()
    of = lambda real: (torch.optim if real else optim)
    both_raise(name, {
        "not a tensor": lambda real: of(real).SGD([1]),
        "not a leaf": lambda real: of(real).SGD([p() * 2]),
        "a set in a group": lambda real: of(real).SGD([{"params": {q}}]),
        "a parameter twice": lambda real: of(real).SGD([{"params": [q]}, {"params": [q]}]),
        "a group that is no dict": lambda real: of(real).SGD([q]).add_param_group([p()]),
        "some names": lambda real: of(real).SGD([("a", p()), p()]),
        "names in one group only": lambda real: of(real).SGD([("a", p())]).add_param_group({"params": [p()]}),
        "step of the base": lambda real: of(real).Optimizer([p()], {}).step(),
        "a required option": lambda real: of(real).Optimizer([p()], {"lr": real_required if real else optim.required}),
        "other groups loaded": lambda real: of(real).SGD([q]).load_state_dict(of(real).SGD([{"params": [p()]}, {"params": [p()]}]).state_dict()),
        "other sizes loaded": lambda real: of(real).SGD([q]).load_state_dict(of(real).SGD([p(), p()]).state_dict()),
        "nesterov without momentum": lambda real: of(real).SGD([q], nesterov=True),
        "fused and foreach": lambda real: of(real).Adam([q], fused=True, foreach=True),
        "fused and differentiable": lambda real: of(real).AdamW([q], fused=True, differentiable=True),
        "two groups for LBFGS": lambda real: of(real).LBFGS([{"params": [q]}, {"params": [p()]}]),
        "a vector for Muon": lambda real: of(real).Muon([q]),
        "an unknown line search": lambda real: of(real).LBFGS([q], line_search_fn="x").step(lambda: lbfgs_loss(q)),
    })

    def lbfgs_loss(q):
        q.grad = None
        loss = (q * q).sum()
        loss.backward()
        return loss

    for what, make in {"a set": lambda m: m.SGD({q}), "a parameter twice in a group": lambda m: m.SGD([q, q])}.items():
        (_, real), (_, ours) = outcome(lambda: make(torch.optim)), outcome(lambda: make(optim))
        check(name, real == ours and real, f"warning for {what}: {real} {ours}")

    # zero_grad both ways, and a group added after a step
    for m in (torch.optim, optim):
        w, v = p(), p()
        opt = m.SGD([w], momentum=0.5)
        (w * 3).sum().backward()
        held = w.grad
        opt.step()
        opt.zero_grad(set_to_none=False)
        check(name, w.grad is held and same(held, torch.zeros(3)), "zero_grad(set_to_none=False)")
        opt.zero_grad()
        check(name, w.grad is None, "zero_grad()")
        opt.add_param_group({"params": v, "lr": 0.5})
        check(name, [g["lr"] for g in opt.param_groups] == [1e-3, 0.5] and opt.param_groups[1]["params"][0] is v and opt.param_groups[1]["momentum"] == 0.5, "added group")

    # hooks: the order they run in, changed arguments, and taking them out
    def hooks(m, everywhere_before, everywhere_after):
        log, w = [], p()
        opt = m.SGD([w])
        handles = [everywhere_before(lambda o, a, k: log.append(("before all", len(a), list(k)))), everywhere_after(lambda o, a, k: log.append("after all")),
                   opt.register_step_pre_hook(lambda o, a, k: log.append("before")), opt.register_step_post_hook(lambda o, a, k: log.append("after"))]
        opt.step()
        opt.step(closure=lambda: 5)
        for handle in handles:
            handle.remove()
        opt.step()
        opt.register_step_pre_hook(lambda o, a, k: (a, {"closure": lambda: "other"}))
        log.append(opt.step())
        opt.register_state_dict_pre_hook(lambda o: log.append("saving"))
        opt.register_state_dict_post_hook(lambda o, s: {**s, "extra": 1})
        opt.register_state_dict_pre_hook(lambda o: log.append("first"), prepend=True)
        state = opt.state_dict()
        log.append(sorted(state))
        opt.register_load_state_dict_pre_hook(lambda o, s: log.append("loading") or {k: v for k, v in s.items() if k != "extra"})
        opt.register_load_state_dict_post_hook(lambda o: log.append("loaded"))
        opt.load_state_dict(state)
        return log
    real = hooks(torch.optim, register_optimizer_step_pre_hook, register_optimizer_step_post_hook)
    ours = hooks(optim, optim.register_optimizer_step_pre_hook, optim.register_optimizer_step_post_hook)
    check("hooks", real == ours, f"{real} {ours}")

    # an optimizer written elsewhere on the base class
    def own(m):
        class Signs(m.Optimizer):
            def __init__(self, params, lr=0.1):
                super().__init__(params, {"lr": lr})

            @torch.no_grad()
            def step(self, closure=None):
                for group in self.param_groups:
                    for w in group["params"]:
                        w.sub_(w.grad.sign() * group["lr"])
                        self.state[w]["seen"] = self.state[w].get("seen", 0) + 1
        w = p()
        opt = Signs([w])
        w.grad = torch.tensor([1.0, -2.0, 0.0])
        opt.step()
        opt.step()
        return w.detach(), opt.state_dict(), repr(opt)
    check(name, same(own(torch.optim), own(optim)), "a subclass")

    # states saved before an option existed, or with plain numbers for the step
    def old(m, kind):
        w = torch.tensor([1.0, 2.0], requires_grad=True)
        opt = getattr(m, kind)([w])
        (w * w).sum().backward()
        opt.step()
        state = opt.state_dict()
        for s in state["state"].values():
            for key in ("step", "mu_product", "eta", "mu"):
                if key in s:
                    s[key] = s[key].item()
        for group in state["param_groups"]:
            group.pop("maximize", None), group.pop("foreach", None)
        opt.load_state_dict(state)
        opt.step()
        return w.detach(), sorted(opt.param_groups[0])
    for kind in OPTIONS:
        if kind not in ("LBFGS", "Muon", "Adafactor"):
            check(name, same(old(torch.optim, kind), old(optim, kind)), f"an old checkpoint of {kind}")

    # a checkpoint in another precision takes the dtype of the parameters; step counts follow the default dtype
    for m in (torch.optim, optim):
        w, d = torch.ones(2, requires_grad=True), torch.ones(2, dtype=torch.float64, requires_grad=True)
        a, b = m.Adam([w]), m.Adam([d])
        w.sum().backward()
        a.step()
        b.load_state_dict(a.state_dict())
        check(name, b.state[d]["exp_avg"].dtype == torch.float64 and b.state[d]["step"].dtype == torch.float32, "loading float32 into float64")
    torch.set_default_dtype(torch.float64)
    real, ours = (run(m, "NAdam", {}, quadratic, torch.float32, steps=5) for m in (torch.optim, optim))
    torch.set_default_dtype(torch.float32)
    check(name, same(real, ours), "with float64 as the default dtype")

    # large tensors, where PyTorch splits the work; complex parameters
    for size in (1000, 100003):
        def big(dtype, size=size):
            g = torch.Generator().manual_seed(5)
            return [torch.randn(size, dtype=dtype, generator=g)], lambda p: (p[0] ** 2).sum() * 0.01
        for kind in ("SGD", "Adam", "RMSprop", "NAdam", "Rprop"):
            check(name, same(*(run(m, kind, {"lr": 0.01}, big, torch.float32, steps=3) for m in (torch.optim, optim))), f"{kind} on {size} numbers")

    def spin(m):
        z = torch.tensor([1 + 2j, -0.5j, 3.0], requires_grad=True)
        opt = m.SGD([z], lr=0.1, momentum=0.9, weight_decay=0.1)
        for _ in range(5):
            opt.zero_grad()
            (z.abs() ** 2).sum().backward()
            opt.step()
        return z.detach()
    check(name, same(torch.view_as_real(spin(torch.optim)), torch.view_as_real(spin(optim))), "SGD on complex numbers")


def muon_without_bfloat16():
    """Where the tensors have no bfloat16 the step is only near PyTorch's: say how near."""
    real, _ = run(torch.optim, "Muon", {}, matrices, torch.float32)
    working, optim._working_dtype = optim._working_dtype, lambda matrix: matrix.dtype
    near, _ = run(optim, "Muon", {}, matrices, torch.float32)
    optim._working_dtype = working
    start, _ = matrices(torch.float32)
    last, kept = real[-3:], near[-3:]
    away = max(((a - b).norm() / (a - s).norm()).item() for a, b, s in zip(last, kept, start))
    print(f"     (Muon without bfloat16: {away:.1%} of the way moved in 25 steps is different; not exact by design)")
    check("Muon without bfloat16", away < 0.05, away)


# ---- learning rates -----------------------------------------------------------------------

class Halve:
    """A rate function that is an object, whose attributes go into the state_dict."""
    def __init__(self, every=7):
        self.every = every

    def __call__(self, epoch):
        return 0.5 ** (epoch // self.every)


def schedules():
    sgd = {"momentum": 0.9}
    S = torch.optim.lr_scheduler
    plain = {
        "LambdaLR": [{"lr_lambda": lambda e: 0.95 ** e}, {"lr_lambda": [lambda e: 1 / (1 + e), Halve()]}],
        "MultiplicativeLR": [{"lr_lambda": lambda e: 0.97}, {"lr_lambda": [lambda e: 1 - 1 / (e + 2), Halve(40)]}],
        "StepLR": [{"step_size": 7}, {"step_size": 1, "gamma": 0.9}],
        "MultiStepLR": [{"milestones": [3, 20, 20, 60]}, {"milestones": [80, 10], "gamma": 0.3}],
        "ConstantLR": [{}, {"factor": 0.3, "total_iters": 30}, {"total_iters": 0}],
        "LinearLR": [{}, {"start_factor": 0.1, "end_factor": 0.7, "total_iters": 50}, {"start_factor": 1.0, "end_factor": 0.0, "total_iters": 90}],
        "ExponentialLR": [{"gamma": 0.93}, {"gamma": 1.01}],
        "PolynomialLR": [{}, {"total_iters": 70, "power": 2.5}, {"total_iters": 101, "power": 0.5}],
        "CosineAnnealingLR": [{"T_max": 10}, {"T_max": 33, "eta_min": 0.001}, {"T_max": 150, "eta_min": 0.2}],
        "CosineAnnealingWarmRestarts": [{"T_0": 9}, {"T_0": 5, "T_mult": 2, "eta_min": 0.001}, {"T_0": 4, "T_mult": 3}],
        "CyclicLR": [{"base_lr": 0.01, "max_lr": 0.1, "step_size_up": 9}, {"base_lr": [0.01, 0.02], "max_lr": [0.3, 0.1], "step_size_up": 5, "step_size_down": 11, "mode": "triangular2"},
                     {"base_lr": 0.01, "max_lr": 0.1, "step_size_up": 12, "mode": "exp_range", "gamma": 0.98},
                     {"base_lr": 0.01, "max_lr": 0.1, "step_size_up": 12, "scale_fn": Halve(2), "scale_mode": "cycle", "cycle_momentum": False},
                     {"base_lr": 0.01, "max_lr": 0.1, "step_size_up": 8, "scale_fn": lambda i: 1 / (i + 1), "scale_mode": "iterations", "base_momentum": 0.6}],
        "OneCycleLR": [{"max_lr": 0.1, "total_steps": 101}, {"max_lr": [0.1, 0.3], "epochs": 11, "steps_per_epoch": 10, "anneal_strategy": "linear"},
                       {"max_lr": 0.1, "total_steps": 120, "three_phase": True, "pct_start": 0.2, "div_factor": 10, "final_div_factor": 50, "base_momentum": 0.7},
                       {"max_lr": 0.1, "total_steps": 105, "cycle_momentum": False, "pct_start": 0.45}],
        "ReduceLROnPlateau": [{}, {"mode": "max", "patience": 2, "cooldown": 3, "factor": 0.5}, {"threshold_mode": "abs", "threshold": 0.01, "patience": 1, "min_lr": [0.01, 0.0]},
                              {"mode": "max", "threshold_mode": "abs", "patience": 0, "factor": 0.7, "eps": 1e-3}],
    }
    made = {
        "SequentialLR": [
            lambda L, o: L.SequentialLR(o, [L.ConstantLR(o, 0.1, 20), L.ExponentialLR(o, 0.9)], [20]),
            lambda L, o: L.SequentialLR(o, [L.LinearLR(o, 0.01, 1.0, 10), L.CosineAnnealingLR(o, 50), L.StepLR(o, 5, 0.5)], [10, 60]),
            lambda L, o: L.SequentialLR(o, [L.LinearLR(o, 0.1, total_iters=4), L.CosineAnnealingWarmRestarts(o, 7, 2)], [4]),
            lambda L, o: L.SequentialLR(o, [L.ChainedScheduler([L.ConstantLR(o, 0.5, 3), L.ExponentialLR(o, 0.9)]), L.PolynomialLR(o, 50)], [30])],
        "ChainedScheduler": [
            lambda L, o: L.ChainedScheduler([L.ConstantLR(o, 0.1, 20), L.ExponentialLR(o, 0.9)]),
            lambda L, o: L.ChainedScheduler([L.LinearLR(o, 0.2, total_iters=15), L.MultiStepLR(o, [30, 60]), L.LambdaLR(o, Halve())][:2], optimizer=o)],
    }
    for name, choices in plain.items():
        made[name] = [lambda L, o, name=name, kw=kw: getattr(L, name)(o, **copy.deepcopy(kw)) for kw in choices]
    mine = types.SimpleNamespace(**{name: getattr(sched, name) for name in sched.__all__})

    measured = random.Random(0)
    measured = [1 / (1 + i // 9) + 0.002 * measured.random() for i in range(101)]

    def go(L, O, make, tensor_lr, kind=("SGD", sgd), swap=None):
        """The rates and momentums over 100 epochs; `swap` puts in a newly made pair at epoch 37 with the states of the old."""
        def pair():
            ps = [torch.ones(2, requires_grad=True), torch.ones(3, requires_grad=True)]
            lr = (lambda v: torch.tensor(v)) if tensor_lr else (lambda v: v)
            o = getattr(O, kind[0])([{"params": ps[:1], "lr": lr(0.05)}, {"params": ps[1:], "lr": lr(0.3)}], **kind[1])
            return o, make(L, o)
        opt, scheduler = pair()
        trail = []
        for i in range(100):
            opt.step()
            args = (measured[i],) if type(scheduler).__name__ == "ReduceLROnPlateau" else ()
            trail.append([copy.deepcopy(scheduler.get_last_lr()), scheduler.last_epoch if hasattr(scheduler, "last_epoch") else None,
                          [copy.deepcopy((g["lr"], g.get("momentum"), g.get("betas"))) for g in opt.param_groups]])
            scheduler.step(*args)
            if i == 37 and swap:
                kept = copy.deepcopy(opt.state_dict()), pickle.loads(pickle.dumps(scheduler.state_dict())) if swap == "pickle" else copy.deepcopy(scheduler.state_dict())
                opt, scheduler = pair()
                opt.load_state_dict(kept[0])
                scheduler.load_state_dict(kept[1])
        return trail, scheduler.state_dict()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, makers in made.items():
            for i, make in enumerate(makers):
                for tensor_lr in (False, True):
                    real, real_state = go(S, torch.optim, make, tensor_lr)
                    ours, our_state = go(mine, optim, make, tensor_lr)
                    off = [e for e, (a, b) in enumerate(zip(real, ours)) if not same(a, b)]
                    check(name, not off, f"option set {i}, tensor rate {tensor_lr}: first wrong at epoch {off[:1]}" + (f" {real[off[0]]} {ours[off[0]]}" if off else ""))
                    check(name + " state_dict", sorted(real_state) == sorted(our_state) and same_state(real_state, our_state), f"option set {i}: {sorted(set(real_state) ^ set(our_state))}")
                    for swap in ("copy", "pickle"):
                        try:
                            again, _ = go(mine, optim, make, tensor_lr, swap=swap)
                        except Exception as error:
                            again = repr(error)
                        check(name + " save and load", same(again, go(S, torch.optim, make, tensor_lr, swap=swap)[0]) and same(again, ours), f"option set {i} {swap} {str(again)[:200]}")
                if name in ("CyclicLR", "OneCycleLR"):
                    check(name, same(*(go(L, O, make, False, ("Adam", {}))[0] for L, O in ((S, torch.optim), (mine, optim)))), f"option set {i} with Adam's betas")
            # going to an epoch by number, and starting at one
            if name not in ("SequentialLR", "ChainedScheduler", "ReduceLROnPlateau"):
                for i, make in enumerate(makers):
                    def jump(L, O):
                        o = O.SGD([{"params": [torch.ones(1, requires_grad=True)], "lr": 0.05}, {"params": [torch.ones(1, requires_grad=True)], "lr": 0.3}], **sgd)
                        s = make(L, o)
                        out = []
                        for epoch in (0, 3, 50, 2, 21, 33.5 if name == "CosineAnnealingWarmRestarts" else 33):
                            s.step(epoch)
                            out.append(list(s.get_last_lr()))
                            s.step()
                            out.append(list(s.get_last_lr()))
                        return out
                    check(name + " step(epoch)", same(jump(S, torch.optim), jump(mine, optim)), f"option set {i}")

                    def resume(L, O):
                        o = O.SGD([{"params": [torch.ones(1, requires_grad=True)], "lr": 0.04, "initial_lr": 0.05, "max_lr": 0.1, "min_lr": 1e-6, "base_momentum": 0.8, "max_momentum": 0.9},
                                   {"params": [torch.ones(1, requires_grad=True)], "lr": 0.2, "initial_lr": 0.3, "max_lr": 0.5, "min_lr": 1e-5, "base_momentum": 0.8, "max_momentum": 0.9}], **sgd)
                        kw = copy.deepcopy(plain[name][i])
                        s = getattr(L, name)(o, **kw, last_epoch=12)
                        out = [list(s.get_last_lr())]
                        for _ in range(20):
                            s.step()
                            out.append(list(s.get_last_lr()))
                        return out
                    real, ours = outcome(lambda: resume(S, torch.optim))[0], outcome(lambda: resume(mine, optim))[0]
                    check(name + " last_epoch=", same(real, ours), f"option set {i}: {str(real)[:150]} {str(ours)[:150]}")

    of = lambda real: (S, torch.optim) if real else (mine, optim)

    def made_with(real, name, *args, **kw):
        L, O = of(real)
        return getattr(L, name)(O.SGD([torch.ones(1, requires_grad=True)], lr=0.1, **({"momentum": 0.9} if not kw.pop("still", False) else {})), *args, **kw)

    two = [{}, {}]
    for name, calls in {
        "LambdaLR": {"two functions for one group": lambda r: made_with(r, "LambdaLR", [abs, abs])},
        "MultiplicativeLR": {"two functions for one group": lambda r: made_with(r, "MultiplicativeLR", [abs, abs]), "a number": lambda r: made_with(r, "MultiplicativeLR", 3)},
        "ConstantLR": {"factor 2": lambda r: made_with(r, "ConstantLR", 2.0), "factor -1": lambda r: made_with(r, "ConstantLR", -1.0)},
        "LinearLR": {"start 0": lambda r: made_with(r, "LinearLR", 0.0), "end 2": lambda r: made_with(r, "LinearLR", 0.5, 2.0)},
        "StepLR": {"not an optimizer": lambda r: of(r)[0].StepLR(3, 3), "resumed without initial_lr": lambda r: made_with(r, "StepLR", 3, last_epoch=4)},
        "CosineAnnealingWarmRestarts": {"T_0=0": lambda r: made_with(r, "CosineAnnealingWarmRestarts", 0), "T_mult=0": lambda r: made_with(r, "CosineAnnealingWarmRestarts", 2, 0),
                                        "eta_min text": lambda r: made_with(r, "CosineAnnealingWarmRestarts", 2, 1, "x"),
                                        "epoch -1": lambda r: made_with(r, "CosineAnnealingWarmRestarts", 2).step(-1)},
        "CyclicLR": {"mode": lambda r: made_with(r, "CyclicLR", 0.1, 0.2, mode="x"), "sizes": lambda r: made_with(r, "CyclicLR", [0.1, 0.2], 0.2),
                     "no momentum": lambda r: of(r)[0].CyclicLR(of(r)[1].Adagrad([torch.ones(1, requires_grad=True)]), 0.1, 0.2), "not an optimizer": lambda r: of(r)[0].CyclicLR(3, 1, 2)},
        "OneCycleLR": {"no length": lambda r: made_with(r, "OneCycleLR", 0.1), "length 0": lambda r: made_with(r, "OneCycleLR", 0.1, 0), "length 1.5": lambda r: made_with(r, "OneCycleLR", 0.1, 1.5),
                       "epochs -1": lambda r: made_with(r, "OneCycleLR", 0.1, epochs=-1, steps_per_epoch=3), "pct 2.0": lambda r: made_with(r, "OneCycleLR", 0.1, 10, pct_start=2.0),
                       "pct 1": lambda r: made_with(r, "OneCycleLR", 0.1, 10, pct_start=1), "strategy": lambda r: made_with(r, "OneCycleLR", 0.1, 10, anneal_strategy="x"),
                       "too many steps": lambda r: [s.step() for s in [made_with(r, "OneCycleLR", 0.1, 3)] for _ in range(5)]},
        "ReduceLROnPlateau": {"factor 1": lambda r: made_with(r, "ReduceLROnPlateau", factor=1.0), "mode": lambda r: made_with(r, "ReduceLROnPlateau", "x"),
                              "threshold_mode": lambda r: made_with(r, "ReduceLROnPlateau", threshold_mode="x"), "min_lr sizes": lambda r: made_with(r, "ReduceLROnPlateau", min_lr=[1, 2]),
                              "not an optimizer": lambda r: of(r)[0].ReduceLROnPlateau(3)},
        "SequentialLR": {"none": lambda r: made_with(r, "SequentialLR", [], []), "another optimizer": lambda r: made_with(r, "SequentialLR", [made_with(r, "StepLR", 2)], []),
                         "milestones": lambda r: of(r)[0].SequentialLR(*(lambda s: (s.optimizer, [s], [3]))(made_with(r, "StepLR", 2))), "not a scheduler": lambda r: made_with(r, "SequentialLR", [3], []),
                         "plateau": lambda r: of(r)[0].SequentialLR(*(lambda s: (s.optimizer, [s], []))(made_with(r, "ReduceLROnPlateau")))},
        "ChainedScheduler": {"none": lambda r: of(r)[0].ChainedScheduler([]), "two optimizers": lambda r: of(r)[0].ChainedScheduler([made_with(r, "StepLR", 2), made_with(r, "StepLR", 2)]),
                             "plateau": lambda r: of(r)[0].ChainedScheduler([made_with(r, "ReduceLROnPlateau")])},
        "LRScheduler": {"get_lr of the base": lambda r: made_with(r, "LRScheduler")},
    }.items():
        both_raise(name + (" bad input" if name != "LRScheduler" else ""), calls)

    def warned(real):
        L, O = of(real)
        o = O.SGD([torch.ones(1, requires_grad=True)], lr=0.1)
        s = L.StepLR(o, 2)
        wrong_order = outcome(s.step)[1]
        o.step()
        return wrong_order, outcome(s.step)[1], outcome(s.get_lr)[1], outcome(lambda: s.step(4))[1]
    check("LRScheduler", warned(True) == warned(False), f"warnings {warned(True)} {warned(False)}")

    def own(real):
        L, O = of(real)

        class Root(L.LRScheduler):
            def get_lr(self):
                return [base / math.sqrt(self.last_epoch + 1) for base in self.base_lrs]
        s = Root(O.SGD([torch.ones(1, requires_grad=True)], lr=0.1))
        return [(s.step(), s.get_last_lr())[1] for _ in range(9)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check("LRScheduler", same(own(True), own(False)), "a subclass")


def same_state(a, b):
    """The states of two schedulers, whatever order their entries are in."""
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(same_state(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(map(same_state, a, b))
    return same(a, b)


# ---- data ---------------------------------------------------------------------------------

class Squares:
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if not -self.n <= i < self.n:
            raise IndexError(i)
        return {"x": torch.full((2, 3), float(i)), "i": i, "half": i / 2, "odd": bool(i % 2), "name": f"n{i}", "pair": (i, [i * i, torch.tensor(i, dtype=torch.int8)])}


Point = collections.namedtuple("Point", "x y")


class Stream:
    """Made an IterableDataset of either library; splits its numbers over the workers."""
    def __init__(self, n, get_worker_info=None, length=None):
        self.start, self.stop, self.ask, self.length = 0, n, get_worker_info, length

    def __iter__(self):
        info = self.ask() if self.ask else None
        return iter(range(self.start, self.stop)) if info is None else iter(range(self.start + info.id, self.stop, info.num_workers))

    def __len__(self):
        if self.length is None:
            raise TypeError("no length")
        return self.length


class RealStream(Stream, real_data.IterableDataset):
    pass


class OurStream(Stream, data.IterableDataset):
    pass


class Noisy:
    """Items with random numbers in them, to see each worker's random state."""
    def __len__(self):
        return 23

    def __getitem__(self, i):
        return i, random.random(), torch.rand(2), random.randrange(1000)


def loading():
    D = {True: real_data, False: data}

    def alike(name, call, detail="", seed=0):
        """The same result, and the default generator left in the same state."""
        results = []
        for real in (True, False):
            torch.manual_seed(seed)
            random.seed(seed)
            result, seen = outcome(lambda: call(D[real]))
            results.append((result, [w for w in seen if w is not DeprecationWarning], torch.rand(3), random.random()))
        check(name, same(results[0], results[1]), f"{detail}: PyTorch {str(results[0])[:300]} here {str(results[1])[:300]}")

    class Plain(data.Dataset[int]):
        pass
    check("Dataset", outcome(lambda: Plain()[0])[0] is NotImplementedError, "no __getitem__")
    for name in ("Dataset", "IterableDataset", "Sampler"):
        alike(name, lambda M: [getattr(M, name)[int].__origin__.__name__, types.new_class("Own", (getattr(M, name)[int],)).__mro__[1].__name__], "typing")
    alike("Sampler", lambda M: list(M.Sampler()), "iter of the base")

    t = [torch.arange(24.0).reshape(12, 2), torch.arange(12), torch.arange(12) % 2 == 0]
    alike("TensorDataset", lambda M: [(len(d), d[3], d[-1], d[2:5], d[torch.tensor([1, 5])], d[[0, 4]]) for d in [M.TensorDataset(*t)]], "items")
    alike("TensorDataset", lambda M: M.TensorDataset(t[0], torch.ones(3)), "sizes")
    alike("Subset", lambda M: [(len(s), s[2], s[[0, 1]], s.__getitems__([1, 2]), s.indices) for s in [M.Subset(M.TensorDataset(*t), [4, 1, 7])]], "items")
    alike("Subset", lambda M: type("Own", (M.Subset,), {"__getitem__": lambda s, i: 1})([1, 2], [0]), "a half-overridden subclass")
    alike("ConcatDataset", lambda M: [(len(c), [c[i] for i in (0, 11, 12, 16, -1, -17)], c.cumulative_sizes) for c in [M.TensorDataset(*t) + M.TensorDataset(*(x[:5] for x in t))]], "items")
    alike("ConcatDataset", lambda M: M.ConcatDataset([range(3), range(0), range(4)])[-8], "index")
    alike("ConcatDataset", lambda M: M.ConcatDataset([range(3), range(0), range(4)])[7], "index past the end")
    alike("ConcatDataset", lambda M: M.ConcatDataset([]), "none")
    alike("StackDataset", lambda M: [(len(s), s[1], s.__getitems__([0, 3])) for s in [M.StackDataset(range(5), M.Subset(range(9), [3, 1, 4, 1, 5]))]], "tuple")
    alike("StackDataset", lambda M: [(len(s), s[1], s.__getitems__([0, 3])) for s in [M.StackDataset(a=range(5), b=M.Subset(range(9), [3, 1, 4, 1, 5]))]], "dict")
    for args, kw in (((), {}), ((range(3),), {"a": range(3)}), ((range(3), range(4)), {}), ((), {"a": range(3), "b": range(4)})):
        alike("StackDataset", lambda M: M.StackDataset(*args, **kw), "bad input")
    stream = {real_data: RealStream, data: OurStream}
    alike("ChainDataset", lambda M: [(len(c), list(c)) for c in [stream[M](3, length=3) + stream[M](4, length=4)]], "items")
    alike("ChainDataset", lambda M: list(M.ChainDataset([range(3)])), "not iterable datasets")
    alike("IterableDataset", lambda M: M.ConcatDataset([stream[M](3)]), "in a ConcatDataset")

    for seed in (0, 1, 42, 2 ** 31 - 1):
        g = lambda: torch.Generator().manual_seed(seed + 1)
        for n, lengths in ((10, [3, 7]), (50000, [40000, 9999, 1]), (10, [0.5, 0.3, 0.2]), (11, [0.4, 0.4, 0.2]), (2, [0.9, 0.1]), (5, [0, 5]), (103, [0.1] * 10)):
            alike("random_split", lambda M: [s.indices for s in M.random_split(range(n), lengths)], f"{n} {lengths}", seed)
            alike("random_split", lambda M: [s.indices for s in M.random_split(range(n), lengths, generator=g())], f"{n} {lengths} generator", seed)
        for n, kw in ((10, {}), (100, {}), (40000, {}), (10, {"num_samples": 25}), (10, {"num_samples": 4}), (10, {"replacement": True}), (1000, {"replacement": True, "num_samples": 77}), (7, {"replacement": True, "num_samples": 64})):
            alike("RandomSampler", lambda M: [list(s) + list(s) + [len(s)] for s in [M.RandomSampler(range(n), **kw)]], f"{n} {kw}", seed)
            alike("RandomSampler", lambda M: [list(s) + list(s) for s in [M.RandomSampler(range(n), generator=g(), **kw)]], f"{n} {kw} generator", seed)
        alike("SubsetRandomSampler", lambda M: [list(s) + [len(s)] for s in [M.SubsetRandomSampler([5, 3, 9, 1, 1, 7])]], "", seed)
        alike("SubsetRandomSampler", lambda M: list(M.SubsetRandomSampler(range(5, 60), generator=g())), "generator", seed)
        for weights, n, kw in (([0.1, 0.9, 0.4, 0.7, 3.0, 0.6], 5, {}), ([0.1, 0.9, 0.4, 0.7, 3.0, 0.6], 6, {"replacement": False}), (torch.rand(300, generator=g()), 500, {})):
            alike("WeightedRandomSampler", lambda M: [list(s) + [len(s)] for s in [M.WeightedRandomSampler(weights, n, **kw)]], f"{n} {kw}", seed)
            alike("WeightedRandomSampler", lambda M: list(M.WeightedRandomSampler(weights, n, generator=g(), **kw)), f"{n} {kw} generator", seed)
        for n, kw in ((10, {"num_replicas": 3, "rank": 1}), (10, {"num_replicas": 3, "rank": 2, "drop_last": True}), (2, {"num_replicas": 7, "rank": 6}), (2, {"num_replicas": 7, "rank": 6, "drop_last": True}),
                      (12, {"num_replicas": 4, "rank": 0, "shuffle": False}), (11, {"num_replicas": 4, "rank": 3, "seed": 5})):
            alike("DistributedSampler", lambda M: [(list(s), s.set_epoch(3), list(s), len(s)) for s in [M.DistributedSampler(range(n), **kw)]], f"{n} {kw}", seed)
    alike("DistributedSampler", lambda M: M.DistributedSampler(range(4), 2, 2), "rank")
    for bad in ({"num_samples": 0}, {"num_samples": 2.5}, {"replacement": 1}):
        alike("RandomSampler", lambda M: M.RandomSampler(range(3), **bad), f"bad input {bad}")
    for bad in (([1, 2], 0), ([1, 2], True), ([1, 2], 3, "yes"), ([[1, 2]], 1), ([1.0], 2, False)):
        alike("WeightedRandomSampler", lambda M: list(M.WeightedRandomSampler(*bad)), f"bad input {bad}")
    alike("SequentialSampler", lambda M: [list(s) + [len(s)] for s in [M.SequentialSampler("abcde")]])
    for n in (0, 1, 9, 10):
        for size in (1, 3, 10):
            for drop in (False, True):
                alike("BatchSampler", lambda M: [(list(s), len(s)) for s in [M.BatchSampler(M.SequentialSampler(range(n)), size, drop)]], f"{n} {size} {drop}")
    for bad in ((0, False), (2.0, False), (True, False), (2, 1)):
        alike("BatchSampler", lambda M: M.BatchSampler(range(3), *bad), f"bad input {bad}")

    batches = {
        "float32 tensors": [torch.ones(2, 3), torch.zeros(2, 3)], "0-d tensors": [torch.tensor(1), torch.tensor(2)], "floats": [1.0, 2], "ints": [1, 2, 3], "bools": [True, False],
        "text": ["a", "b"], "bytes": [b"a", b"b"], "dicts": [{"a": 1, "b": torch.ones(1)}, {"a": 2, "b": torch.zeros(1)}], "ordered": [collections.OrderedDict(a=1.5), collections.OrderedDict(a=2.5)],
        "defaultdict": [collections.defaultdict(int, a=1), collections.defaultdict(int, a=2)], "tuples": [(1, 2.0), (3, 4.0)], "lists": [[1, [2.0]], [3, [4.0]]], "named": [Point(1, torch.ones(2)), Point(2, torch.zeros(2))],
        "read-only dict": [types.MappingProxyType({"a": 1}), types.MappingProxyType({"a": 2})], "ranges": [range(2), range(2, 4)], "deque": [collections.deque([1, 2.0]), collections.deque([3, 4.0])],
        "unequal lists": [[1], [1, 2]], "unequal tensors": [torch.ones(2), torch.ones(3)], "sets": [{1}, {2}], "None": [None, None], "complex": [1j, 2j], "tuple batch": (1, 2), "int8": [torch.tensor([1], dtype=torch.int8)] * 3,
        "empty tensors": [torch.ones(0, 2)] * 2, "with gradients": [torch.ones(2, requires_grad=True)] * 2, "empty": []}
    for what, batch in batches.items():
        alike("default_collate", lambda M: M.default_collate(batch), what)
        alike("default_collate", lambda M: type(M.default_collate(batch)).__name__, what + " type")
        alike("default_convert", lambda M: M.default_convert(batch), what)
        alike("default_convert", lambda M: M.default_convert(tuple(batch)), what + " in a tuple")

    # whole passes: each is gone through twice, then the global random state is compared
    g = lambda: torch.Generator().manual_seed(11)
    loaders = {
        "plain": lambda M: M.DataLoader(Squares(10), batch_size=4),
        "one by one": lambda M: M.DataLoader(Squares(3)),
        "shuffled": lambda M: M.DataLoader(Squares(10), batch_size=4, shuffle=True),
        "shuffled, drop_last": lambda M: M.DataLoader(Squares(10), batch_size=4, shuffle=True, drop_last=True),
        "generator": lambda M: M.DataLoader(Squares(10), batch_size=3, shuffle=True, generator=g()),
        "no batches": lambda M: M.DataLoader(Squares(5), batch_size=None, shuffle=True),
        "sampler": lambda M: M.DataLoader(Squares(10), batch_size=4, sampler=M.SubsetRandomSampler([1, 4, 8, 9, 2])),
        "list as sampler": lambda M: M.DataLoader(Squares(10), batch_size=2, sampler=[3, 1, 2]),
        "batch_sampler": lambda M: M.DataLoader(Squares(10), batch_sampler=M.BatchSampler(M.RandomSampler(range(10)), 3, True)),
        "list as batch_sampler": lambda M: M.DataLoader(Squares(10), batch_sampler=[[1, 2], [3], [4, 5, 6]]),
        "replacement": lambda M: M.DataLoader(Squares(10), batch_size=7, sampler=M.RandomSampler(range(10), replacement=True, num_samples=70, generator=g())),
        "collate_fn": lambda M: M.DataLoader(Squares(10), batch_size=4, collate_fn=lambda b: [s["i"] for s in b], shuffle=True),
        "tensors": lambda M: M.DataLoader(M.TensorDataset(*t), batch_size=5, shuffle=True),
        "a list": lambda M: M.DataLoader([1.5, 2.5, 3.5], batch_size=2),
        "split": lambda M: M.DataLoader(M.random_split(M.TensorDataset(*t), [8, 4])[0], batch_size=3, shuffle=True),
        "stacked": lambda M: M.DataLoader(M.StackDataset(a=range(5), b=M.TensorDataset(t[0][:5])), batch_size=2),
        "random items": lambda M: M.DataLoader(Noisy(), batch_size=4, shuffle=True),
        "stream": lambda M: M.DataLoader(stream[M](10), batch_size=4),
        "stream, drop_last": lambda M: M.DataLoader(stream[M](10), batch_size=4, drop_last=True),
        "stream, exact": lambda M: M.DataLoader(stream[M](8), batch_size=4),
        "stream, no batches": lambda M: M.DataLoader(stream[M](4), batch_size=None),
        "stream with length": lambda M: M.DataLoader(stream[M](10, length=10), batch_size=4),
        "stream with a wrong length": lambda M: M.DataLoader(stream[M](10, length=4), batch_size=4),
    }

    def pass_twice(loader):
        length = outcome(lambda: len(loader))[0]
        return length, list(loader), [batch for batch in loader], loader.batch_size, loader.drop_last, loader.num_workers

    for what, make in loaders.items():
        for seed in (0, 7):
            alike("DataLoader", lambda M: pass_twice(make(M)), what, seed)
    alike("DataLoader", lambda M: [next(iter(M.DataLoader(Squares(64), batch_size=2, sampler=M.RandomSampler(range(64), replacement=True)))), torch.rand(1)], "only the first batch")

    bad = {"workers": {"num_workers": -1}, "timeout": {"timeout": -1}, "prefetch": {"prefetch_factor": 2}, "persistent": {"persistent_workers": True}, "context": {"multiprocessing_context": "spawn"},
           "sampler and shuffle": {"sampler": [1], "shuffle": True}, "batch_sampler and size": {"batch_sampler": [[1]], "batch_size": 2}, "batch_sampler and drop_last": {"batch_sampler": [[1]], "drop_last": True},
           "no batches, drop_last": {"batch_size": None, "drop_last": True}, "size 0": {"batch_size": 0}}
    for what, kw in bad.items():
        alike("DataLoader bad input", lambda M: M.DataLoader(range(3), **kw), what)
    for what, kw in {"shuffle": {"shuffle": True}, "sampler": {"sampler": [1]}, "batch_sampler": {"batch_sampler": [[1]]}}.items():
        alike("DataLoader bad input", lambda M: M.DataLoader(stream[M](3), **kw), "stream with " + what)
    alike("DataLoader bad input", lambda M: setattr(M.DataLoader(range(3)), "batch_size", 4), "setting batch_size")
    alike("DataLoader bad input", lambda M: M.DataLoader([], shuffle=True), "shuffling nothing")
    alike("get_worker_info", lambda M: M.get_worker_info(), "outside")
    with_workers(stream, alike, pass_twice)


def set_share(worker):
    """A worker_init_fn as PyTorch's manual writes it: gives every worker its own part of a stream."""
    info = real_data.get_worker_info() or data.get_worker_info()
    share = math.ceil(info.dataset.stop / info.num_workers)
    info.dataset.start, info.dataset.stop = worker * share, min(info.dataset.stop, (worker + 1) * share)


class Asking(Squares):
    def __init__(self, n, ask):
        super().__init__(n)
        self.ask = ask

    def __getitem__(self, i):
        info = self.ask()
        return i, info.id, info.num_workers, info.seed % 2 ** 53, info.dataset is self


class Broken(Squares):
    def __getitem__(self, i):
        if i == 5:
            raise KeyError("five")
        return i


def with_workers(stream, alike, pass_twice):
    """Against real worker processes."""
    Dl = "DataLoader with num_workers"
    ask = lambda M: M.get_worker_info
    g = lambda: torch.Generator().manual_seed(3)
    for workers in (1, 3):
        kw = {"num_workers": workers}
        alike(Dl, lambda M: pass_twice(M.DataLoader(Squares(10), batch_size=3, shuffle=True, **kw)), f"{kw} shuffled")
        alike(Dl, lambda M: pass_twice(M.DataLoader(Noisy(), batch_size=2, shuffle=True, **kw)), f"{kw} random items")
        alike(Dl, lambda M: pass_twice(M.DataLoader(Noisy(), batch_size=2, persistent_workers=True, generator=g(), **kw)), f"{kw} persistent workers")
        alike(Dl, lambda M: pass_twice(M.DataLoader(stream[M](11), batch_size=2, **kw)), f"{kw} every worker the whole stream")
        alike(Dl, lambda M: pass_twice(M.DataLoader(stream[M](11, ask(M)), batch_size=2, **kw)), f"{kw} stream shared out")
        alike(Dl, lambda M: pass_twice(M.DataLoader(stream[M](17), batch_size=2, worker_init_fn=set_share, prefetch_factor=4, **kw)), f"{kw} shared out by worker_init_fn")
        alike("get_worker_info", lambda M: pass_twice(M.DataLoader(Asking(9, ask(M)), batch_size=2, **kw)), f"{kw}")
        alike(Dl, lambda M: list(M.DataLoader(Broken(9), batch_size=2, **kw)), f"{kw} an item that raises")
        alike(Dl, lambda M: [next(iter(M.DataLoader(Squares(64), batch_size=2, sampler=M.RandomSampler(range(64), True, generator=gen), **kw))) for gen in [g()]], f"{kw} first batch only")

        def ahead(M):
            gen = g()
            loader = M.DataLoader([0] * 640, batch_size=8, sampler=M.RandomSampler([0] * 640, True, generator=gen), **kw)
            it = iter(loader)
            got = [next(it) for _ in range(3)]
            return got, gen.get_state()
        alike(Dl, ahead, f"{kw} how far ahead the sampler is read")


# ---- everything -----------------------------------------------------------------------------

LEFT_OUT = {
    "SparseAdam": "needs sparse gradients", "functional": "the functions behind the classes", "swa_utils": "averaged models; a part of its own",
    "swap_in_optimizer_params_and_state": "only for tracing a step with torch.compile", "lr_scheduler": "a module: every name of it is above",
    "DFIterDataPipe": "data pipes", "IterDataPipe": "data pipes", "MapDataPipe": "data pipes", "DataChunk": "data pipes", "_DatasetKind": "internal",
    "argument_validation": "data pipes", "functional_datapipe": "data pipes", "guaranteed_datapipes_determinism": "data pipes", "non_deterministic": "data pipes",
    "runtime_validation": "data pipes", "runtime_validation_disabled": "data pipes"}

if __name__ == "__main__":
    optimizers()
    base_class()
    muon_without_bfloat16()
    schedules()
    loading()
    for name in [*torch.optim.__all__, *torch.optim.lr_scheduler.__all__, *real_data.__all__]:
        if name not in tally and name not in LEFT_OUT:
            check(name, False, "no check")
    for name in [*optim.__all__, *sched.__all__, *data.__all__]:
        if name not in tally and not name.startswith("register_"):
            check(name, False, "no check")
    for name, (good, total) in tally.items():
        print(f"{name}: {good}/{total}")
    print("left out:", ", ".join(LEFT_OUT))
    good, total = (sum(column) for column in zip(*tally.values()))
    print(f"total: {good}/{total}")
    sys.exit(good != total)
