"""torch.optim: the optimizers, with PyTorch's update formulas in PyTorch's order.

Every optimizer here takes one parameter at a time through the sequence of
in-place operations PyTorch uses on a CPU, so the weights agree to the last bit
when the operations underneath do. The arguments that only choose a faster
route to the same step (`foreach`, `fused`, `capturable`, `differentiable`) are
accepted, kept in the parameter groups, and otherwise ignored.

Three habits keep the last bit:

- `x.add_(y, alpha=a)` is one fused multiply-add, so it is never written `x + a * y`;
- `addcdiv` is written out as `x + (y * a) / z`, which is the same numbers;
- a number divided by a tensor is the tensor's reciprocal times the number.
"""
import copy as _copy
import itertools as _itertools
import math as _math
import os as _os
import warnings as _warnings
from collections import OrderedDict as _OrderedDict, defaultdict as _defaultdict
from functools import wraps as _wraps

if _os.environ.get("PARTY_TORCH_ON") == "torch":
    import torch
else:
    import party.torch as torch

__all__ = ["Adadelta", "Adafactor", "Adagrad", "Adam", "AdamW", "Adamax", "ASGD", "LBFGS", "Muon", "NAdam", "Optimizer", "RAdam", "RMSprop", "Rprop", "SGD",
           "register_optimizer_step_post_hook", "register_optimizer_step_pre_hook"]


class _Required:
    def __repr__(self):
        return "<required parameter>"


required = _Required()      # the default of an option every parameter group has to give


# ---- hooks --------------------------------------------------------------------------------

class _Handle:
    """What registering a hook gives back: `remove()` takes the hook out again."""
    _ids = _itertools.count()

    def __init__(self, hooks, hook, first=False):
        self.id, self._hooks = next(self._ids), hooks
        hooks[self.id] = hook
        if first:
            hooks.move_to_end(self.id, last=False)

    def remove(self):
        self._hooks.pop(self.id, None)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()


_every_step_before, _every_step_after = _OrderedDict(), _OrderedDict()
_HOOKS = ("_optimizer_step_pre_hooks", "_optimizer_step_post_hooks", "_optimizer_state_dict_pre_hooks", "_optimizer_state_dict_post_hooks",
          "_optimizer_load_state_dict_pre_hooks", "_optimizer_load_state_dict_post_hooks")


def register_optimizer_step_pre_hook(hook):
    """Call `hook(optimizer, args, kwargs)` before the step of every optimizer."""
    return _Handle(_every_step_before, hook)


def register_optimizer_step_post_hook(hook):
    """Call `hook(optimizer, args, kwargs)` after the step of every optimizer."""
    return _Handle(_every_step_after, hook)


def _with_hooks(step):
    @_wraps(step)
    def hooked(self, *args, **kwargs):
        for hook in [*_every_step_before.values(), *self._optimizer_step_pre_hooks.values()]:
            changed = hook(self, (self, *args), kwargs)
            if changed is not None:
                if not (isinstance(changed, tuple) and len(changed) == 2):
                    raise RuntimeError(f"{step} must return None or a tuple of (new_args, new_kwargs), but got {changed}.")
                (self, *args), kwargs = changed
        out = step(self, *args, **kwargs)
        for hook in [*self._optimizer_step_post_hooks.values(), *_every_step_after.values()]:
            hook(self, (self, *args), kwargs)
        return out
    hooked.hooked = True
    return hooked


# ---- small helpers ------------------------------------------------------------------------

def _scalar(x):
    """An option as its formulas use it: a one-element tensor loses its dimensions, a number stays."""
    return x.squeeze() if torch.is_tensor(x) and x.dim() else x


def _number(x):
    return x.item() if torch.is_tensor(x) else x


def _count_dtype():
    """The dtype of the step counts, which follows the default dtype."""
    return torch.float64 if torch.get_default_dtype() == torch.float64 else torch.float32


def _count(value):
    return torch.tensor(float(value), dtype=_count_dtype())


def _typename(x):
    kind = type(x)
    return kind.__name__ if kind.__module__ in ("builtins", "") else f"{kind.__module__}.{kind.__name__}"


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _need_lr(lr, message="Invalid learning rate: {}"):
    _need(not torch.is_tensor(lr) or lr.numel() == 1, "Tensor lr must be 1-element")
    _need(0.0 <= lr, message.format(lr))


def _need_betas(betas):
    for i in (0, 1):
        _need(0.0 <= betas[i] < 1.0, f"Invalid beta parameter at index {i}: {betas[i]}")


def _need_one_route(foreach, differentiable, fused):
    if fused and differentiable:
        raise RuntimeError("`fused` does not support `differentiable`")
    if fused and foreach:
        raise RuntimeError("`fused` and `foreach` cannot be `True` together.")


def _add_quotient(x, top, bottom, scale=1):
    """x += scale * top / bottom, in addcdiv_'s order."""
    x.add_((top if scale == 1 else top * scale) / bottom)


# ---- the base -----------------------------------------------------------------------------

class Optimizer:
    """The parameter groups, the state of every parameter, and saving and loading them.

    An optimizer of this file writes only `_update(p, grad, group)`; one written
    elsewhere overrides `step`, as with PyTorch's.
    """

    _added_later = {}           # options that checkpoints from before they existed lack, and what they mean there
    _counts = ("step",)         # state that old checkpoints hold as plain numbers
    _takes_complex = False

    def __init__(self, params, defaults):
        self.defaults = defaults
        self._ready()
        if torch.is_tensor(params):
            raise TypeError(f"params argument given to the optimizer should be an iterable of Tensors or dicts, but got {_typename(params)}")
        if isinstance(params, set):
            _warnings.warn("optimizer parameters need to be organized in ordered collections, but the ordering of tensors in sets will change between runs. "
                           "Please use a list instead. This will be an error in a future release.", FutureWarning, stacklevel=2)
        self.state = _defaultdict(dict)
        self.param_groups = []
        groups = list(params)
        _need(groups, "optimizer got an empty parameter list")
        if not isinstance(groups[0], dict):
            groups = [{"params": groups}]
        for group in groups:
            self.add_param_group(group)

    def _ready(self):
        for name in _HOOKS:
            self.__dict__.setdefault(name, _OrderedDict())
        kind = type(self)
        if not getattr(kind.step, "hooked", False):
            kind.step = _with_hooks(kind.step)

    def __getstate__(self):
        return {"defaults": self.defaults, "state": self.state, "param_groups": self.param_groups}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._ready()
        self.defaults.setdefault("differentiable", False)
        for group in self.param_groups:
            for name, value in self._added_later.items():
                group.setdefault(name, value)
            for p in group["params"]:
                own = self.state.get(p, {})
                for name in self._counts:
                    if name in own and not torch.is_tensor(own[name]):
                        own[name] = _count(own[name])

    def __repr__(self):
        lines = [type(self).__name__ + " ("]
        for i, group in enumerate(self.param_groups):
            lines.append(f"Parameter Group {i}")
            lines += [f"    {key}: {group[key]}" for key in sorted(group) if key != "params"]
        return "\n".join(lines) + "\n)"

    # -- hooks
    def register_step_pre_hook(self, hook):
        return _Handle(self._optimizer_step_pre_hooks, hook)

    def register_step_post_hook(self, hook):
        return _Handle(self._optimizer_step_post_hooks, hook)

    def register_state_dict_pre_hook(self, hook, prepend=False):
        return _Handle(self._optimizer_state_dict_pre_hooks, hook, prepend)

    def register_state_dict_post_hook(self, hook, prepend=False):
        return _Handle(self._optimizer_state_dict_post_hooks, hook, prepend)

    def register_load_state_dict_pre_hook(self, hook, prepend=False):
        return _Handle(self._optimizer_load_state_dict_pre_hooks, hook, prepend)

    def register_load_state_dict_post_hook(self, hook, prepend=False):
        return _Handle(self._optimizer_load_state_dict_post_hooks, hook, prepend)

    # -- saving and loading
    def state_dict(self):
        """{"state": ..., "param_groups": ...}, with every parameter replaced by its number."""
        for hook in self._optimizer_state_dict_pre_hooks.values():
            hook(self)
        numbers, groups, start = {}, [], 0
        for group in self.param_groups:
            for i, p in enumerate(group["params"], start):
                numbers.setdefault(id(p), i)
            start += len(group["params"])
            groups.append({**{k: v for k, v in group.items() if k != "params"}, "params": [numbers[id(p)] for p in group["params"]]})
        out = {"state": {numbers[id(k)] if torch.is_tensor(k) else k: v for k, v in self.state.items()}, "param_groups": groups}
        for hook in self._optimizer_state_dict_post_hooks.values():
            changed = hook(self, out)
            out = out if changed is None else changed
        return out

    def load_state_dict(self, state_dict):
        """Take over what `state_dict` gave, the state in the dtype of each parameter."""
        state_dict = state_dict.copy()
        for hook in self._optimizer_load_state_dict_pre_hooks.values():
            changed = hook(self, state_dict)
            state_dict = state_dict if changed is None else changed
        groups, saved = self.param_groups, _copy.deepcopy(state_dict["param_groups"])
        _need(len(groups) == len(saved), "loaded state dict has a different number of parameter groups")
        _need(all(len(g["params"]) == len(s["params"]) for g, s in zip(groups, saved)),
              "loaded state dict contains a parameter group that doesn't match the size of optimizer's group")
        params = {i: p for g, s in zip(groups, saved) for i, p in zip(s["params"], g["params"])}

        def fitted(p, value, key=None):
            if torch.is_tensor(value):
                return value if key == "step" or not p.dtype.is_floating_point else value.to(p.dtype)
            if isinstance(value, dict):
                return {k: fitted(p, v, k) for k, v in value.items()}
            if hasattr(type(value), "__iter__") and not isinstance(value, (str, bytes)):
                return type(value)(fitted(p, v) for v in value)
            return value

        state = _defaultdict(dict)
        for key, value in state_dict["state"].items():
            if key in params:
                state[params[key]] = fitted(params[key], value)
            else:
                state[key] = value
        for group, new in zip(groups, saved):
            new["params"] = group["params"]
            if "param_names" in group:
                new.setdefault("param_names", group["param_names"])
        self.__setstate__({"state": state, "param_groups": saved})
        for hook in self._optimizer_load_state_dict_post_hooks.values():
            hook(self)

    # -- the parameters
    def add_param_group(self, param_group):
        """Optimize more parameters, with their own options where `param_group` gives them."""
        if not isinstance(param_group, dict):
            raise TypeError(f"param_group must be a dict, but got {type(param_group)}")
        params = param_group["params"]
        if isinstance(params, set):
            raise TypeError("optimizer parameters need to be organized in ordered collections, but the ordering of tensors in sets will change between runs. "
                            "Please use a list instead.")
        params = [params] if torch.is_tensor(params) else list(params)
        names = [p[0] for p in params if isinstance(p, tuple)]
        params = param_group["params"] = [p[1] if isinstance(p, tuple) else p for p in params]
        if names:
            _need(len(names) == len(params), "all optimizer params should be with/without names. Some param names are missing")
            param_group["param_names"] = names
        for p in params:
            if not torch.is_tensor(p):
                raise TypeError(f"optimizer can only optimize Tensors, but one of the params is {_typename(p)}")
            _need(self.defaults.get("differentiable") or p.is_leaf or getattr(p, "retains_grad", False), "can't optimize a non-leaf Tensor")
        for name, default in self.defaults.items():
            _need(default is not required or name in param_group, f"parameter group didn't specify a value of required optimization parameter {name}")
            param_group.setdefault(name, default)
        ids = {id(p) for p in params}
        if len(ids) != len(params):
            _warnings.warn("optimizer contains a parameter group with duplicate parameters; in future, this will cause an error; "
                           "see github.com/pytorch/pytorch/issues/40967 for more information", stacklevel=3)
        for group in self.param_groups:
            _need(("param_names" in param_group) == ("param_names" in group), "all optimizer param groups should be with/without names. cannot add param group "
                  f"{'with names' if 'param_names' in param_group else 'without names'} to the optimizer")
        _need(not any(id(p) in ids for group in self.param_groups for p in group["params"]), "some parameters appear in more than one parameter group")
        self.param_groups.append(param_group)

    def zero_grad(self, set_to_none=True):
        """Forget the gradients, or fill them with zeros."""
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if set_to_none:
                    p.grad = None
                else:
                    if p.grad.requires_grad:
                        p.grad = p.grad.detach()
                    p.grad.zero_()

    def step(self, closure=None):
        raise NotImplementedError


class _EachParameter(Optimizer):
    """An optimizer whose step updates one parameter after the other."""

    def step(self, closure=None):
        """Move every parameter that has a gradient; gives back what `closure` gave."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        with torch.no_grad():
            for group in self.param_groups:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    if p.dtype.is_complex and not self._takes_complex:
                        raise RuntimeError(f"{type(self).__name__} does not support complex parameters here")
                    self._update(p, -p.grad if group.get("maximize") else p.grad, group)
        return loss

    def _started(self, p, *zeros):
        """The state of `p`, made on its first step: a count and a tensor of zeros for every name."""
        state = self.state[p]
        if not state:
            state["step"] = _count(0)
            for name in zeros:
                state[name] = torch.zeros_like(p)
        return state


# ---- gradient descent ---------------------------------------------------------------------

class SGD(_EachParameter):
    _added_later = {"nesterov": False, "maximize": False, "foreach": None, "differentiable": False, "fused": False}
    _takes_complex = True

    def __init__(self, params, lr=1e-3, momentum=0, dampening=0, weight_decay=0, nesterov=False, *, maximize=False, foreach=None, differentiable=False, fused=None):
        _need(not torch.is_tensor(lr) or lr.numel() == 1, "Tensor lr must be 1-element")
        _need(not lr < 0.0, f"Invalid learning rate: {lr}")
        _need(not momentum < 0.0, f"Invalid momentum value: {momentum}")
        _need(not weight_decay < 0.0, f"Invalid weight_decay value: {weight_decay}")
        _need(not nesterov or (momentum > 0 and dampening == 0), "Nesterov momentum requires a momentum and zero dampening")
        super().__init__(params, dict(lr=lr, momentum=momentum, dampening=dampening, weight_decay=weight_decay, nesterov=nesterov, maximize=maximize,
                                      foreach=foreach, differentiable=differentiable, fused=fused))
        _need_one_route(foreach, differentiable, fused)

    def _update(self, p, grad, group):
        momentum = group["momentum"]
        if group["weight_decay"] != 0:
            grad = grad.add(p, alpha=_number(group["weight_decay"]))
        if momentum != 0:
            state = self.state[p]
            buf = state.get("momentum_buffer")
            if buf is None:
                buf = state["momentum_buffer"] = grad.detach().clone()
            else:
                buf.mul_(momentum).add_(grad, alpha=1 - group["dampening"])
            grad = grad.add(buf, alpha=momentum) if group["nesterov"] else buf
        p.add_(grad, alpha=-_number(group["lr"]))


class ASGD(_EachParameter):
    _added_later = {"foreach": None, "maximize": False, "differentiable": False, "capturable": False}
    _counts = ("step", "eta", "mu")

    def __init__(self, params, lr=1e-2, lambd=1e-4, alpha=0.75, t0=1e6, weight_decay=0, foreach=None, maximize=False, differentiable=False, capturable=False):
        _need_lr(lr)
        _need(0.0 <= lambd, f"Invalid lambd value: {lambd}")
        _need(0.0 <= alpha, f"Invalid alpha value: {alpha}")
        _need(0.0 <= weight_decay, f"Invalid weight_decay value: {weight_decay}")
        super().__init__(params, dict(lr=lr, lambd=lambd, alpha=alpha, t0=t0, weight_decay=weight_decay, foreach=foreach, maximize=maximize,
                                      differentiable=differentiable, capturable=capturable))

    def _update(self, p, grad, group):
        lr, lambd, state = _scalar(group["lr"]), group["lambd"], self.state[p]
        if not state:
            state.update(step=_count(0), eta=_count(lr), mu=_count(1), ax=torch.zeros_like(p))
        mu, ax, eta = state["mu"], state["ax"], state["eta"]
        state["step"] += 1
        if group["weight_decay"] != 0:
            grad = grad.add(p, alpha=group["weight_decay"])
        rate = eta.item()
        p.mul_(1 - lambd * rate)
        p.add_(grad, alpha=-rate)
        if mu.item() != 1:
            ax.add_(p.sub(ax).mul_(mu))
        else:
            ax.copy_(p)
        step = state["step"].item()
        eta.copy_(torch.as_tensor(lr / ((1 + lambd * lr * step) ** group["alpha"])))
        mu.copy_(torch.as_tensor(1 / max(1, step - group["t0"])))


class Rprop(_EachParameter):
    _added_later = {"foreach": None, "maximize": False, "differentiable": False, "capturable": False}

    def __init__(self, params, lr=1e-2, etas=(0.5, 1.2), step_sizes=(1e-6, 50), *, capturable=False, foreach=None, maximize=False, differentiable=False):
        _need_lr(lr)
        _need(0.0 < etas[0] < 1.0 < etas[1], f"Invalid eta values: {etas[0]}, {etas[1]}")
        super().__init__(params, dict(lr=lr, etas=etas, step_sizes=step_sizes, foreach=foreach, maximize=maximize, differentiable=differentiable, capturable=capturable))

    def _update(self, p, grad, group):
        state = self._started(p, "prev")
        if "step_size" not in state:
            state["step_size"] = torch.full_like(grad, _number(group["lr"]))
        shrink, grow = group["etas"]
        state["step"] += 1
        sign = grad.mul(state["prev"]).sign()
        sign[sign > 0] = grow
        sign[sign < 0] = shrink
        sign[sign == 0] = 1
        size = state["step_size"].mul_(sign).clamp_(*group["step_sizes"])
        grad = grad.clone()
        grad[sign == shrink] = 0
        p.addcmul_(grad.sign(), size, value=-1)
        state["prev"].copy_(grad)


# ---- the Adam family ----------------------------------------------------------------------

class Adam(_EachParameter):
    _added_later = {"amsgrad": False, "maximize": False, "foreach": None, "capturable": False, "differentiable": False, "decoupled_weight_decay": False, "fused": None}

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, amsgrad=False, *, foreach=None, maximize=False, capturable=False,
                 differentiable=False, fused=None, decoupled_weight_decay=False):
        _need(not (torch.is_tensor(lr) and foreach and not capturable), "lr as a Tensor is not supported for capturable=False and foreach=True")
        _need_lr(lr)
        _need(0.0 <= eps, f"Invalid epsilon value: {eps}")
        for i in (0, 1):
            _need(not torch.is_tensor(betas[i]) or betas[i].numel() == 1, f"Tensor betas[{i}] must be 1-element")
        _need_betas(betas)
        _need(0.0 <= weight_decay, f"Invalid weight_decay value: {weight_decay}")
        _need(all(isinstance(b, float) for b in betas[:2]) or all(torch.is_tensor(b) for b in betas[:2]), "betas must be either both floats or both Tensors")
        for i in (0, 1):
            _need(not (torch.is_tensor(betas[i]) and foreach and not capturable), f"betas[{i}] as a Tensor is not supported for capturable=False and foreach=True")
        super().__init__(params, dict(lr=lr, betas=(_scalar(betas[0]), _scalar(betas[1])), eps=eps, weight_decay=weight_decay, amsgrad=amsgrad, maximize=maximize,
                                      foreach=foreach, capturable=capturable, differentiable=differentiable, fused=fused,
                                      decoupled_weight_decay=decoupled_weight_decay))
        _need_one_route(foreach, differentiable, fused)

    def _update(self, p, grad, group):
        lr, (beta1, beta2), decay = _scalar(group["lr"]), map(_scalar, group["betas"]), group["weight_decay"]
        state = self._started(p, "exp_avg", "exp_avg_sq", *(["max_exp_avg_sq"] if group["amsgrad"] else []))
        mean, square = state["exp_avg"], state["exp_avg_sq"]
        state["step"] += 1
        if decay != 0:
            if group["decoupled_weight_decay"]:
                p.mul_(1 - lr * decay)
            else:
                grad = grad.add(p, alpha=_number(decay))
        mean.lerp_(grad, _number(1 - (beta1.to(p.dtype) if torch.is_tensor(beta1) else beta1)))
        square.mul_(beta2).addcmul_(grad, grad, value=_number(1 - beta2))
        step = state["step"].item()
        size = lr / (1 - beta1 ** step)
        if group["amsgrad"]:
            square = state["max_exp_avg_sq"].copy_(torch.maximum(state["max_exp_avg_sq"], square))
        _add_quotient(p, mean, (square.sqrt() / (1 - beta2 ** step) ** 0.5).add_(group["eps"]), _number(-size))


class AdamW(Adam):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2, amsgrad=False, *, maximize=False, foreach=None, capturable=False,
                 differentiable=False, fused=None):
        super().__init__(params, lr, betas, eps, weight_decay, amsgrad, foreach=foreach, maximize=maximize, capturable=capturable,
                         differentiable=differentiable, fused=fused, decoupled_weight_decay=True)

    def __setstate__(self, state):
        super().__setstate__(state)
        for group in self.param_groups:
            group["decoupled_weight_decay"] = True


class Adamax(_EachParameter):
    _added_later = {"foreach": None, "maximize": False, "differentiable": False, "capturable": False}

    def __init__(self, params, lr=2e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, foreach=None, *, maximize=False, differentiable=False, capturable=False):
        _need_lr(lr)
        _need(0.0 <= eps, f"Invalid epsilon value: {eps}")
        _need_betas(betas)
        _need(0.0 <= weight_decay, f"Invalid weight_decay value: {weight_decay}")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, foreach=foreach, maximize=maximize,
                                      differentiable=differentiable, capturable=capturable))

    def _update(self, p, grad, group):
        beta1, beta2 = group["betas"]
        state = self._started(p, "exp_avg", "exp_inf")
        state["step"] += 1
        if group["weight_decay"] != 0:
            grad = grad.add(p, alpha=group["weight_decay"])
        mean, largest = state["exp_avg"], state["exp_inf"]
        mean.lerp_(grad, 1 - beta1)
        largest.copy_(torch.maximum(largest.mul_(beta2), grad.abs().add_(group["eps"])))
        _add_quotient(p, mean, largest, _number(-(_scalar(group["lr"]) / (1 - beta1 ** state["step"].item()))))


class NAdam(_EachParameter):
    _added_later = {"maximize": False, "foreach": None, "capturable": False, "differentiable": False, "decoupled_weight_decay": False}
    _counts = ("step", "mu_product")

    def __init__(self, params, lr=2e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, momentum_decay=4e-3, decoupled_weight_decay=False, *, foreach=None,
                 maximize=False, capturable=False, differentiable=False):
        _need_lr(lr)
        _need(0.0 <= eps, f"Invalid epsilon value: {eps}")
        _need_betas(betas)
        _need(0.0 <= weight_decay, f"Invalid weight_decay value: {weight_decay}")
        _need(0.0 <= momentum_decay, f"Invalid momentum_decay value: {momentum_decay}")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, momentum_decay=momentum_decay,
                                      decoupled_weight_decay=decoupled_weight_decay, maximize=maximize, foreach=foreach, capturable=capturable,
                                      differentiable=differentiable))

    def _update(self, p, grad, group):
        lr, (beta1, beta2), decay = _scalar(group["lr"]), group["betas"], group["momentum_decay"]
        state = self.state[p]
        if not state:
            state.update(step=_count(0), mu_product=_count(1), exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
        mean, square = state["exp_avg"], state["exp_avg_sq"]
        state["step"] += 1
        step = state["step"].item()
        if group["weight_decay"] != 0:
            if group["decoupled_weight_decay"]:
                p.mul_(1 - lr * group["weight_decay"])
            else:
                grad = grad.add(p, alpha=group["weight_decay"])
        mu = beta1 * (1.0 - 0.5 * (0.96 ** (step * decay)))
        mu_next = beta1 * (1.0 - 0.5 * (0.96 ** ((step + 1) * decay)))
        state["mu_product"] *= mu
        product = state["mu_product"].item()
        mean.lerp_(grad, 1 - beta1)
        square.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
        bottom = square.div(1 - beta2 ** step).sqrt().add_(group["eps"])
        _add_quotient(p, grad, bottom, _number(-lr * (1.0 - mu) / (1.0 - product)))
        _add_quotient(p, mean, bottom, _number(-lr * mu_next / (1.0 - product * mu_next)))


class RAdam(_EachParameter):
    _added_later = {"foreach": None, "maximize": False, "differentiable": False, "decoupled_weight_decay": False, "capturable": False}

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, decoupled_weight_decay=False, *, foreach=None, maximize=False,
                 capturable=False, differentiable=False):
        _need_lr(lr)
        _need(0.0 <= eps, f"Invalid epsilon value: {eps}")
        _need_betas(betas)
        _need(0.0 <= weight_decay, f"Invalid weight_decay value: {weight_decay}")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, maximize=maximize, foreach=foreach, capturable=capturable,
                                      decoupled_weight_decay=decoupled_weight_decay, differentiable=differentiable))

    def _update(self, p, grad, group):
        lr, (beta1, beta2) = _scalar(group["lr"]), group["betas"]
        state = self._started(p, "exp_avg", "exp_avg_sq")
        mean, square = state["exp_avg"], state["exp_avg_sq"]
        state["step"] += 1
        step = state["step"].item()
        if group["weight_decay"] != 0:
            if group["decoupled_weight_decay"]:
                p.mul_(1 - lr * group["weight_decay"])
            else:
                grad = grad.add(p, alpha=group["weight_decay"])
        mean.lerp_(grad, 1 - beta1)
        square.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
        correction = 1 - beta2 ** step
        move = mean / (1 - beta1 ** step) * lr
        length = 2 / (1 - beta2) - 1
        so_far = length - 2 * step * (beta2 ** step) / correction
        if so_far > 5.0:
            rectify = ((so_far - 4) * (so_far - 2) * length / ((length - 4) * (length - 2) * so_far)) ** 0.5
            move = move * ((1 / square.sqrt().add_(group["eps"])) * correction ** 0.5) * rectify
        p.add_(move, alpha=-1.0)


# ---- by the size of past gradients --------------------------------------------------------

class Adagrad(_EachParameter):
    _added_later = {"foreach": None, "maximize": False, "differentiable": False, "fused": None}

    def __init__(self, params, lr=1e-2, lr_decay=0, weight_decay=0, initial_accumulator_value=0, eps=1e-10, foreach=None, *, maximize=False,
                 differentiable=False, fused=None):
        _need_lr(lr)
        _need(0.0 <= lr_decay, f"Invalid lr_decay value: {lr_decay}")
        _need(0.0 <= weight_decay, f"Invalid weight_decay value: {weight_decay}")
        _need(0.0 <= initial_accumulator_value, f"Invalid initial_accumulator_value value: {initial_accumulator_value}")
        _need(0.0 <= eps, f"Invalid epsilon value: {eps}")
        super().__init__(params, dict(lr=lr, lr_decay=lr_decay, eps=eps, weight_decay=weight_decay, initial_accumulator_value=initial_accumulator_value,
                                      foreach=foreach, maximize=maximize, differentiable=differentiable, fused=fused))
        _need_one_route(foreach, differentiable, fused)
        for group in self.param_groups:
            for p in group["params"]:
                self._begin(p)

    def _begin(self, p):
        self.state[p].update(step=_count(0), sum=torch.full_like(p, self.defaults["initial_accumulator_value"]))

    def _update(self, p, grad, group):
        if not self.state[p]:
            self._begin(p)
        state = self.state[p]
        state["step"] += 1
        if group["weight_decay"] != 0:
            grad = grad.add(p, alpha=group["weight_decay"])
        size = _scalar(group["lr"]) / (1 + (state["step"].item() - 1) * group["lr_decay"])
        state["sum"].addcmul_(grad, grad, value=1)
        _add_quotient(p, grad, state["sum"].sqrt().add_(group["eps"]), _number(-size))


class Adadelta(_EachParameter):
    _added_later = {"foreach": None, "maximize": False, "differentiable": False, "capturable": False}

    def __init__(self, params, lr=1.0, rho=0.9, eps=1e-6, weight_decay=0, foreach=None, *, capturable=False, maximize=False, differentiable=False):
        _need_lr(lr)
        _need(0.0 <= rho <= 1.0, f"Invalid rho value: {rho}")
        _need(0.0 <= eps, f"Invalid epsilon value: {eps}")
        _need(0.0 <= weight_decay, f"Invalid weight_decay value: {weight_decay}")
        super().__init__(params, dict(lr=lr, rho=rho, eps=eps, weight_decay=weight_decay, maximize=maximize, capturable=capturable, foreach=foreach,
                                      differentiable=differentiable))

    def _update(self, p, grad, group):
        rho, eps = group["rho"], group["eps"]
        state = self._started(p, "square_avg", "acc_delta")
        square, moved = state["square_avg"], state["acc_delta"]
        state["step"] += 1
        if group["weight_decay"] != 0:
            grad = grad.add(p, alpha=group["weight_decay"])
        square.mul_(rho).addcmul_(grad, grad, value=1 - rho)
        delta = moved.add(eps).sqrt_().div_(square.add(eps).sqrt_()).mul_(grad)
        moved.mul_(rho).addcmul_(delta, delta, value=1 - rho)
        p.add_(delta, alpha=-_number(group["lr"]))


class RMSprop(_EachParameter):
    _added_later = {"momentum": 0, "centered": False, "foreach": None, "maximize": False, "differentiable": False, "capturable": False}

    def __init__(self, params, lr=1e-2, alpha=0.99, eps=1e-8, weight_decay=0, momentum=0, centered=False, capturable=False, foreach=None, maximize=False,
                 differentiable=False):
        _need_lr(lr)
        _need(0.0 <= eps, f"Invalid epsilon value: {eps}")
        _need(0.0 <= momentum, f"Invalid momentum value: {momentum}")
        _need(0.0 <= weight_decay, f"Invalid weight_decay value: {weight_decay}")
        _need(0.0 <= alpha, f"Invalid alpha value: {alpha}")
        super().__init__(params, dict(lr=lr, momentum=momentum, alpha=alpha, eps=eps, centered=centered, weight_decay=weight_decay, capturable=capturable,
                                      foreach=foreach, maximize=maximize, differentiable=differentiable))

    def _update(self, p, grad, group):
        alpha, momentum = group["alpha"], group["momentum"]
        state = self._started(p, "square_avg", *(["momentum_buffer"] if momentum > 0 else []), *(["grad_avg"] if group["centered"] else []))
        square = state["square_avg"]
        state["step"] += 1
        if group["weight_decay"] != 0:
            grad = grad.add(p, alpha=group["weight_decay"])
        square.mul_(alpha).addcmul_(grad, grad, value=1 - alpha)
        if group["centered"]:
            mean = state["grad_avg"].lerp_(grad, 1 - alpha)
            size = square.addcmul(mean, mean, value=-1).sqrt_()
        else:
            size = square.sqrt()
        size.add_(group["eps"])
        if momentum > 0:
            buf = state["momentum_buffer"].mul_(momentum)
            _add_quotient(buf, grad, size)
            p.add_(buf, alpha=-_number(group["lr"]))
        else:
            _add_quotient(p, grad, size, -_number(group["lr"]))


class Adafactor(_EachParameter):
    _added_later = {"foreach": None}

    def __init__(self, params, lr=1e-2, beta2_decay=-0.8, eps=(None, 1e-3), d=1.0, weight_decay=0.0, *, foreach=None, maximize=False):
        _need_lr(lr, "Learning rate should be >= 0 but is: {}")
        _need(0.0 >= beta2_decay, f"beta2_decay should be <= 0 but is: {beta2_decay}")
        _need(eps[0] is None or 0.0 <= eps[0], f"epsilon1 should be >= 0 but is: {eps[0]}")
        _need(0.0 <= eps[1], f"epsilon2 should be >= 0 but is: {eps[1]}")
        _need(1.0 <= d, f"Clipping threshold d should be >= 1 but is: {d}")
        _need(0.0 <= weight_decay, f"weight_decay should be >= 0 but is: {weight_decay}")
        super().__init__(params, dict(lr=lr, beta2_decay=beta2_decay, eps=eps, d=d, weight_decay=weight_decay, foreach=foreach, maximize=maximize))

    def _update(self, p, grad, group):
        lr, (floor, least) = _scalar(group["lr"]), group["eps"]
        if floor is None:       # the first parameter of a group decides for all of them
            floor = torch.finfo(next(q for q in group["params"] if q.grad is not None).dtype).eps
        state = self.state[p]
        if not state:
            state["step"] = _count(0)
            if grad.dim() > 1:
                state["row_var"] = grad.new_zeros((*grad.shape[:-1], 1))
                state["col_var"] = grad.new_zeros((*grad.shape[:-2], 1, grad.shape[-1]))
            else:
                state["variance"] = torch.zeros_like(grad)
        state["step"] += 1
        step = state["step"].item()
        weight = step ** group["beta2_decay"]
        rate = min(lr, 1 / (step ** 0.5))
        size = max(least, p.norm(2).item() / (p.numel() ** 0.5)) * rate
        if group["weight_decay"] != 0:
            p.mul_(1 - lr * group["weight_decay"])
        if grad.dim() > 1:
            for name, dim in (("row_var", -1), ("col_var", -2)):
                norm = grad.norm(p=2, dim=dim, keepdim=True)
                state[name].lerp_(norm.mul_(norm).div_(grad.size(dim)), weight)
            update = state["row_var"] @ state["col_var"]
            update.div_(state["row_var"].mean(dim=-2, keepdim=True).clamp_(min=floor))
        else:
            update = state["variance"].lerp_(grad * grad, weight).clone()
        update.clamp_(min=floor * floor).rsqrt_().mul_(grad)
        shrink = max(1.0, update.norm(2).item() / ((update.numel() ** 0.5) * group["d"]))
        p.add_(update, alpha=_number(-size / shrink))


# ---- orthogonal steps ---------------------------------------------------------------------

def _working_dtype(matrix):
    """bfloat16 where there are tensors of it, or else the dtype of `matrix`."""
    try:
        return torch.zeros((), dtype=torch.bfloat16).dtype
    except (AttributeError, NotImplementedError):
        return matrix.dtype


def _mix(x, a, b, beta, alpha):
    """beta * x + alpha * (a @ b); bfloat16 needs addmm, which rounds once where this would round at every step."""
    if x.dtype in (torch.float32, torch.float64):
        return x * beta + (a @ b) * alpha
    return torch.addmm(x, a, b, beta=beta, alpha=alpha)


def _orthogonal(matrix, coefficients, steps, eps):
    """`matrix` with its singular values pushed towards 1, by `steps` rounds of a cubic iteration.

    PyTorch does this in bfloat16; so does this where the tensors have it, and in
    the dtype of `matrix`, which is more precise, where they do not.
    """
    _need(steps < 100, "Number of steps must be less than 100 for computational efficiency")
    _need(len(matrix.shape) == 2, "Input tensor gradient must be a 2D matrix")
    _need(len(coefficients) == 3, "Coefficients must be a tuple of exactly 3 values")
    a, b, c = coefficients
    tall = matrix.size(0) > matrix.size(1)
    x = matrix.to(_working_dtype(matrix))
    if tall:
        x = x.T
    x = x / x.norm().clamp(min=eps)
    for _ in range(steps):
        gram = x @ x.T
        x = _mix(x, _mix(gram, gram, gram, b, c), x, a, 1)
    return x.T if tall else x


class Muon(_EachParameter):
    def __init__(self, params, lr=1e-3, weight_decay=0.1, momentum=0.95, nesterov=True, ns_coefficients=(3.4445, -4.7750, 2.0315), eps=1e-7, ns_steps=5,
                 adjust_lr_fn=None):
        _need_lr(lr, "Learning rate should be >= 0 but is: {}")
        _need(0.0 <= momentum, f"momentum should be >= 0 but is: {momentum}")
        _need(0.0 <= weight_decay, f"weight decay should be >= 0 but is: {weight_decay}")
        _need(adjust_lr_fn in (None, "original", "match_rms_adamw", "spectral_unclamped"), f"Adjust learning rate function {adjust_lr_fn} is not supported")
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov, ns_coefficients=ns_coefficients, eps=eps,
                                      ns_steps=ns_steps, adjust_lr_fn=adjust_lr_fn))
        for group in self.param_groups:
            for p in group["params"]:
                _need(p.dim() == 2, f"Muon only supports 2D parameters whereas we found a parameter with size: {p.size()}")

    def _update(self, p, grad, group):
        lr, momentum, state = _scalar(group["lr"]), group["momentum"], self.state[p]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(grad)
        buf = state["momentum_buffer"].lerp_(grad, 1 - momentum)
        update = _orthogonal(grad.lerp(buf, momentum) if group["nesterov"] else buf, group["ns_coefficients"], group["ns_steps"], group["eps"])
        rows, columns = p.shape
        if group["adjust_lr_fn"] == "match_rms_adamw":
            ratio = 0.2 * _math.sqrt(max(rows, columns))
        elif group["adjust_lr_fn"] == "spectral_unclamped":
            ratio = _math.sqrt(rows / columns)
        else:
            ratio = _math.sqrt(max(1, rows / columns))
        p.mul_(1 - lr * group["weight_decay"])
        p.add_(update, alpha=_number(-(lr * ratio)))


# ---- L-BFGS -------------------------------------------------------------------------------

def _cubic_minimum(x1, f1, g1, x2, f2, g2, bounds=None):
    """Where the cubic through two points with these values and slopes is least, kept in `bounds`."""
    low, high = bounds or ((x1, x2) if x1 <= x2 else (x2, x1))
    d1 = g1 + g2 - 3 * (f1 - f2) / (x1 - x2)
    square = d1 ** 2 - g1 * g2
    if not square >= 0:
        return (low + high) / 2.0
    d2 = square.sqrt()
    if x1 <= x2:
        at = x2 - (x2 - x1) * ((g2 + d2 - d1) / (g2 - g1 + 2 * d2))
    else:
        at = x1 - (x1 - x2) * ((g1 + d2 - d1) / (g1 - g2 + 2 * d2))
    return min(max(at, low), high)


def _strong_wolfe(try_step, t, d, f, g, slope, c1=1e-4, c2=0.9, tolerance_change=1e-9, max_ls=25):
    """A step along `d` that meets the strong Wolfe conditions: (loss, gradient, step, tries).

    A point is (step, loss, gradient, slope along d). First the step grows until
    two points enclose a good one, then the interval between them is narrowed.
    """
    longest = d.abs().max()

    def point(t):
        loss, grad = try_step(t)
        return t, loss, grad, grad.dot(d)

    previous, new = (0, f, g.clone(), slope), point(t)
    tries, rounds, found = 1, 0, None
    while rounds < max_ls:
        if new[1] > f + c1 * new[0] * slope or (rounds > 1 and new[1] >= previous[1]):
            ends = [previous, new]
            break
        if abs(new[3]) <= -c2 * slope:
            found = new
            break
        if new[3] >= 0:
            ends = [previous, new]
            break
        t = new[0]
        step = _cubic_minimum(previous[0], previous[1], previous[3], t, new[1], new[3], bounds=(t + 0.01 * (t - previous[0]), t * 10))
        previous, new = new, point(step)
        tries += 1
        rounds += 1
    else:
        ends = [(0, f, g, slope), new]
    if found is not None:
        return found[1], found[2], found[0], tries

    stuck = False
    low, high = (0, 1) if ends[0][1] <= ends[1][1] else (1, 0)
    while rounds < max_ls:
        if abs(ends[1][0] - ends[0][0]) * longest < tolerance_change:
            break
        t = _cubic_minimum(ends[0][0], ends[0][1], ends[0][3], ends[1][0], ends[1][1], ends[1][3])
        left, right = min(ends[0][0], ends[1][0]), max(ends[0][0], ends[1][0])
        margin = 0.1 * (right - left)
        if min(right - t, t - left) < margin:       # too close to an end: the second time running, move in from it
            if stuck or t >= right or t <= left:
                t = right - margin if abs(t - right) < abs(t - left) else left + margin
                stuck = False
            else:
                stuck = True
        else:
            stuck = False
        new = point(t)
        tries += 1
        rounds += 1
        if new[1] > f + c1 * t * slope or new[1] >= ends[low][1]:
            ends[high] = new
            low, high = (0, 1) if ends[0][1] <= ends[1][1] else (1, 0)
        else:
            good = abs(new[3]) <= -c2 * slope
            if not good and new[3] * (ends[high][0] - ends[low][0]) >= 0:
                ends[high] = ends[low]
            ends[low] = new
            if good:
                break
    return ends[low][1], ends[low][2], ends[low][0], tries


class LBFGS(Optimizer):
    def __init__(self, params, lr=1, max_iter=20, max_eval=None, tolerance_grad=1e-7, tolerance_change=1e-9, history_size=100, line_search_fn=None, *,
                 maximize=False):
        _need_lr(lr)
        super().__init__(params, dict(lr=lr, max_iter=max_iter, max_eval=max_iter * 5 // 4 if max_eval is None else max_eval, tolerance_grad=tolerance_grad,
                                      tolerance_change=tolerance_change, history_size=history_size, line_search_fn=line_search_fn, maximize=maximize))
        _need(len(self.param_groups) == 1, "LBFGS doesn't support per-parameter options (parameter groups)")

    def _flat_grad(self):
        group = self.param_groups[0]
        flat = torch.cat([(p.new_zeros(p.numel()) if p.grad is None else p.grad.reshape(-1)) for p in group["params"]], 0)
        return flat.neg_() if group.get("maximize") else flat

    def _move(self, step, direction):
        start = 0
        for p in self.param_groups[0]["params"]:
            p.add_(direction[start:start + p.numel()].reshape(p.shape), alpha=_number(step))
            start += p.numel()

    def step(self, closure):
        """Run up to max_iter iterations; `closure` clears the gradients, computes the loss and gives it back."""
        group = self.param_groups[0]
        params, state = group["params"], self.state[group["params"][0]]
        if any(p.dtype.is_complex for p in params):
            raise RuntimeError("LBFGS does not support complex parameters here")
        sign = -1 if group.get("maximize") else 1
        max_iter, max_eval, change = group["max_iter"], group["max_eval"], group["tolerance_change"]

        def evaluate():
            with torch.enable_grad():
                return closure()

        def settled(grad):
            return grad.abs().max() <= group["tolerance_grad"]

        with torch.no_grad():
            state.setdefault("func_evals", 0)
            state.setdefault("n_iter", 0)
            first_loss = evaluate()
            loss, grad, evaluations = sign * float(first_loss), self._flat_grad(), 1
            state["func_evals"] += 1
            if settled(grad):
                return first_loss
            for iteration in range(1, max_iter + 1):
                state["n_iter"] += 1
                d = self._direction(state, grad, group["history_size"])
                if state.get("prev_flat_grad") is None:
                    state["prev_flat_grad"] = grad.clone()
                else:
                    state["prev_flat_grad"].copy_(grad)
                before = state["prev_loss"] = loss
                t = _scalar(group["lr"])
                if state["n_iter"] == 1:
                    t = min(1.0, 1.0 / grad.abs().sum()) * t
                state["d"], state["t"] = d, t
                slope = grad.dot(d)
                if slope > -change:
                    break
                used = 0
                if group["line_search_fn"] is not None:
                    if group["line_search_fn"] != "strong_wolfe":
                        raise RuntimeError("only 'strong_wolfe' is supported")
                    start = [p.clone() for p in params]

                    def try_step(t):
                        self._move(t, d)
                        loss = sign * float(evaluate())
                        grad = self._flat_grad()
                        for p, at in zip(params, start):
                            p.copy_(at)
                        return loss, grad

                    loss, grad, t, used = _strong_wolfe(try_step, t, d, loss, grad, slope, max_ls=max_eval - evaluations)
                    state["t"] = t
                    self._move(t, d)
                    done = settled(grad)
                else:
                    self._move(t, d)
                    if iteration != max_iter:
                        loss = sign * float(evaluate())
                        grad = self._flat_grad()
                        done = settled(grad)
                        used = 1
                evaluations += used
                state["func_evals"] += used
                if iteration == max_iter or evaluations >= max_eval or done or d.mul(t).abs().max() <= change or abs(loss - before) < change:
                    break
        return first_loss

    @staticmethod
    def _direction(state, grad, history_size):
        """Downhill, as the last `history_size` steps and changes of the gradient bend it."""
        if state["n_iter"] == 1:
            state.update(old_dirs=[], old_stps=[], ro=[], H_diag=1)
            return grad.neg()
        changes, steps, ro = state["old_dirs"], state["old_stps"], state["ro"]
        y, s = grad.sub(state["prev_flat_grad"]), state["d"].mul(state["t"])
        ys = y.dot(s)
        if ys > 1e-10:
            if len(changes) == history_size:
                for kept in (changes, steps, ro):
                    kept.pop(0)
            changes.append(y)
            steps.append(s)
            ro.append(1.0 / ys)
            state["H_diag"] = ys / y.dot(y)
        al = state.setdefault("al", [None] * history_size)
        q = grad.neg()
        for i in range(len(changes) - 1, -1, -1):
            al[i] = steps[i].dot(q) * ro[i]
            q.add_(changes[i], alpha=_number(-al[i]))
        r = torch.mul(q, state["H_diag"])
        for i in range(len(changes)):
            r.add_(steps[i], alpha=_number(al[i] - changes[i].dot(r) * ro[i]))
        return r
