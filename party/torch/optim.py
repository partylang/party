"""party.torch.optim: the steps are taken in compiled code, one call for all parameters."""
from . import _core


class Optimizer:
    def __init__(self, params, defaults):
        params = list(params)
        if params and isinstance(params[0], dict):
            self.param_groups = [{**defaults, **group, "params": list(group["params"])} for group in params]
        else:
            self.param_groups = [{**defaults, "params": params}]

    def zero_grad(self, set_to_none=True):
        for group in self.param_groups:
            _core.zero_grad([p._h for p in group["params"]])


class Adam(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps})
        self._turn = 0

    def step(self):
        self._turn += 1
        for group in self.param_groups:
            _core.adam_step([p._h for p in group["params"]], float(group["lr"]), float(group["betas"][0]), float(group["betas"][1]),
                            float(group["eps"]), self._turn)


class SGD(Optimizer):
    def __init__(self, params, lr=1e-3):
        super().__init__(params, {"lr": lr})

    def step(self):
        for group in self.param_groups:
            _core.sgd_step([p._h for p in group["params"]], float(group["lr"]))
