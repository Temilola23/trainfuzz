"""Load a `trainfuzz check` setup file and check that it can be compared across layouts."""

import importlib.util
import inspect
import os
import sys

# name -> the arguments check passes
REQUIRED = {"build_model": (), "make_batch": ("step",), "loss_fn": ("model", "batch")}
OPTIONAL = {"make_optimizer": ("params",), "tp_plan": ("model",), "fsdp_units": ("model",)}


class SetupError(Exception):
    """The setup file cannot be checked as written; the message says what to change."""


class Setup:
    def __init__(self, path, mod):
        self.path, self.mod = path, mod
        self.build_model = mod.build_model
        self.make_batch = mod.make_batch
        self.loss_fn = mod.loss_fn
        self.make_optimizer = getattr(mod, "make_optimizer", None)
        self.tp_plan = getattr(mod, "tp_plan", None)
        self.fsdp_units = getattr(mod, "fsdp_units", None)


def load_setup(path):
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise SetupError(f"{path}: no such file")
    if not path.endswith(".py"):
        raise SetupError(f"{path}: a setup file is a Python file ending in .py")
    d = os.path.dirname(path)
    if d not in sys.path:  # the setup file may import its neighbours
        sys.path.insert(0, d)
    spec = importlib.util.spec_from_file_location("trainfuzz_setup", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as e:
        raise SetupError(f"{path} failed to import: {type(e).__name__}: {e}") from e
    for name, args in {**REQUIRED, **OPTIONAL}.items():
        fn = getattr(mod, name, None)
        want = f"{name}({', '.join(args)})"
        if fn is None:
            if name in REQUIRED:
                raise SetupError(
                    f"{path} defines no {want}; a setup file needs build_model(), make_batch(step) and "
                    "loss_fn(model, batch)"
                )
            continue
        if not callable(fn):
            raise SetupError(f"{name} in {path} is not a function")
        try:
            inspect.signature(fn).bind(*args)
        except TypeError:
            raise SetupError(f"check calls {want}; {path} defines {name}{inspect.signature(fn)}") from None
    return Setup(path, mod)


def map_batch(batch, fn):
    """Apply fn to every tensor in a tensor, tuple, list or dict batch (nested), keeping its structure."""
    import torch

    if isinstance(batch, torch.Tensor):
        return fn(batch)
    if isinstance(batch, dict):
        return {k: map_batch(v, fn) for k, v in batch.items()}
    if isinstance(batch, (tuple, list)):
        return type(batch)(map_batch(v, fn) for v in batch)
    return batch


def tensors(batch):
    out = []
    map_batch(batch, out.append)
    return out


def local_batch(batch, dtype, dp=1, dpr=0):
    """This rank's slice of the global batch: floating tensors cast to dtype, every tensor split along dim 0 into
    dp equal parts (the data-parallel rank dpr takes part dpr)."""

    def one(t):
        if t.is_floating_point():
            t = t.to(dtype)
        if dp > 1 and t.dim():
            n = t.shape[0] // dp
            t = t[dpr * n : (dpr + 1) * n]
        return t

    return map_batch(batch, one)


def same(a, b):
    import torch

    ta, tb = tensors(a), tensors(b)
    return len(ta) == len(tb) and all(
        x.shape == y.shape and x.dtype == y.dtype and torch.equal(x, y) for x, y in zip(ta, tb)
    )


def call(what, fn, *args):
    try:
        return fn(*args)
    except SetupError:
        raise
    except Exception as e:
        raise SetupError(f"{what} raised in the single-process run: {type(e).__name__}: {e}") from e


def validate(setup, seed, dtype, dp, par):
    """Checks that run before any rank starts. Each one catches a setup that would make the sharded run differ
    from the single-process run for reasons of its own."""
    try:
        _validate(setup, seed, dtype, dp, par)
    except SetupError:
        raise
    except Exception as e:
        raise SetupError(f"the setup raised in the single-process run: {type(e).__name__}: {e}") from e


def _validate(setup, seed, dtype, dp, par):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    m1 = call("build_model()", setup.build_model)
    if not isinstance(m1, nn.Module):
        raise SetupError(f"build_model() returned {type(m1).__name__}, not a torch.nn.Module")
    if not any(p.requires_grad for p in m1.parameters()):
        raise SetupError("build_model() returned a model with no trainable parameters")
    torch.manual_seed(seed)
    m2 = call("build_model()", setup.build_model)
    s1, s2 = m1.state_dict(), m2.state_dict()
    if s1.keys() != s2.keys() or not all(torch.equal(s1[k], s2[k]) for k in s1):
        raise SetupError(
            "build_model() gave different weights for the same seed; every rank builds its own copy, so "
            "initialize from torch's global random generator (check seeds it) or from fixed values"
        )
    b1, b2 = call("make_batch(0)", setup.make_batch, 0), call("make_batch(0)", setup.make_batch, 0)
    ts = tensors(b1)
    if not ts:
        raise SetupError("make_batch(0) returned no tensors; return a tensor, or a tuple, list or dict of tensors")
    if not same(b1, b2):
        raise SetupError(
            "make_batch(0) returned different data on two calls; every rank and the single-process run call it, "
            "so derive the batch from step alone, e.g. with torch.Generator().manual_seed(step)"
        )
    sizes = {t.shape[0] for t in ts if t.dim()}
    if dp > 1:
        if len(sizes) != 1:
            raise SetupError(
                f"the batch tensors have different sizes in dim 0 ({sorted(sizes)}); data parallelism splits every "
                "tensor along dim 0, so they must share the batch dimension"
            )
        (bs,) = sizes
        if bs % dp:
            raise SetupError(
                f"batch size {bs} does not divide by the {dp} data-parallel ranks of --parallel {par}; use a batch "
                "size that does, so every rank gets an equal slice"
            )
    if par in ("tp", "fsdp2+tp") and setup.tp_plan is None:
        raise SetupError(
            f"--parallel {par} needs tp_plan(model) in {setup.path}: return a dict from module names to "
            'torch.distributed.tensor.parallel styles, e.g. {"fc1": ColwiseParallel(), "fc2": RowwiseParallel()}'
        )
    loss = call("loss_fn(model, batch)", setup.loss_fn, m1.to(dtype), local_batch(b1, dtype))
    if not isinstance(loss, torch.Tensor) or loss.numel() != 1 or not loss.requires_grad:
        raise SetupError("loss_fn(model, batch) must return a one-element tensor that requires grad")
