"""The training step both sides of a check run: the single-process reference and every rank of the sharded run."""

import torch
import torch.nn as nn

from trainfuzz.check.setup import SetupError, local_batch
from trainfuzz.dcp.blocks import clip_grads, no_parallel
from trainfuzz.dcp.runtime import DT, canon, full_of, gather

PARALLEL = ("fsdp2", "tp", "fsdp2+tp", "ddp", "none")
DEFAULT_OPTIM = "AdamW(lr=1e-3)"


def build(setup, seed, dtype):
    torch.manual_seed(seed)
    return setup.build_model().to(DT[dtype])


def make_optimizer(setup, model):
    params = [p for p in model.parameters() if p.requires_grad]
    if setup.make_optimizer is not None:
        return setup.make_optimizer(params)
    return torch.optim.AdamW(params, lr=1e-3)


def fsdp_units(setup, model):
    """Modules to shard on their own before the root: the setup's fsdp_units(model), else every child of an
    nn.Sequential, nn.ModuleList or nn.ModuleDict (transformer blocks, experts, layers), innermost first."""
    if setup.fsdp_units is not None:
        return list(setup.fsdp_units(model))
    out = []
    for m in reversed(list(model.modules())):
        if isinstance(m, (nn.Sequential, nn.ModuleList, nn.ModuleDict)):
            out.extend(
                c
                for c in m.children()
                if not isinstance(c, (nn.ModuleList, nn.ModuleDict)) and any(True for _ in c.parameters())
            )
    return out


def replicate_rest(model, mesh):
    """torchtitan's NoParallel for every module the TP plan left with plain parameters, so the optimizer and the
    gradient clip see DTensors only."""
    from torch.distributed.tensor import DTensor

    for name, m in model.named_modules():
        own = [p for p in m.parameters(recurse=False) if not isinstance(p, DTensor)]
        if not own:
            continue
        if any(isinstance(p, DTensor) for p in m.parameters()):
            raise SetupError(
                f"tp_plan shards children of {name or 'the root module'} but leaves its own parameters "
                f"({', '.join(n for n, _ in m.named_parameters(recurse=False))}) plain; give them a style in tp_plan "
                "or move them into a child module"
            )
        no_parallel(m, mesh)


def parallelize(setup, model, par, mesh, find_unused=False):
    """mesh: None (ddp, none), the 1-D mesh (fsdp2, tp) or the 2-D (dp, tp) mesh (fsdp2+tp)."""
    if par == "none":
        return model
    if par == "ddp":
        from torch.nn.parallel import DistributedDataParallel as DDP

        return DDP(model, find_unused_parameters=find_unused)
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor.parallel import parallelize_module

    fmesh = mesh
    if par in ("tp", "fsdp2+tp"):
        tmesh = mesh if par == "tp" else mesh["tp"]
        parallelize_module(model, tmesh, setup.tp_plan(model))
        replicate_rest(model, tmesh)
        if par == "tp":
            return model
        fmesh = mesh["dp"]
    for u in fsdp_units(setup, model):
        fully_shard(u, mesh=fmesh)
    fully_shard(model, mesh=fmesh)
    return model


def full_grads(model):
    return {canon(n): full_of(p.grad) for n, p in model.named_parameters() if p.grad is not None}


def run_steps(setup, model, opt, steps, cfg, dp=1, dpr=0, mark=None, on_step=None):
    """One optimizer step per entry of steps. on_step(step, record) gets the step's loss on this rank's slice of the
    batch, the full gradients before clipping, the total norm the clip returned, and the full model and optimizer
    state after the step (runtime.gather)."""
    mark = mark or (lambda s, sub: None)
    params = [p for p in model.parameters() if p.requires_grad]
    clip = {"max": cfg["max_norm"], "norm": float(cfg["clip"]), "impl": "torch"} if cfg.get("clip") else None
    for s in steps:
        mark(s, "batch")
        batch = local_batch(setup.make_batch(s), DT[cfg["dtype"]], dp, dpr)
        model.train()
        mark(s, "fwd")
        loss = setup.loss_fn(model, batch)
        mark(s, "bwd")
        loss.backward()
        mark(s, "grad")
        grads = full_grads(model)
        gnorm = None
        if clip:
            mark(s, "clip")
            gnorm = clip_grads(params, clip)
        mark(s, "opt")
        opt.step()
        opt.zero_grad(set_to_none=True)
        mark(s, "state")
        state = gather(model, opt)
        if on_step is not None:
            on_step(s, dict(loss=float(full_of(loss)), grads=grads, gnorm=gnorm, state=state))


def reference(setup, cfg, nsteps):
    """The single-process run: initial state and one record per step."""
    model = build(setup, cfg["seed"], cfg["dtype"])
    opt = make_optimizer(setup, model)
    init = gather(model, opt)
    recs = {}
    run_steps(setup, model, opt, range(nsteps), cfg, on_step=recs.__setitem__)
    return init, recs
