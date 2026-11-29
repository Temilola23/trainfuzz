"""Compare a sharded run with the single-process run and describe the first difference.

Within a step the order is loss, gradients (before clipping), the clip's total norm, parameters and buffers after
the optimizer step, then optimizer state. Within a phase tensors come in model order. A difference is either a
value of rank 0's full tensor outside the tolerance, or another rank whose full tensor is not bitwise equal to rank
0's (every rank's full_tensor() should return the same bytes)."""

import math

import torch

from trainfuzz.dcp.runtime import cmp_states, tol

PHASE_OF = {"g": "grad", "p": "param", "b": "param", "o": "optim"}


def tolerance(dtype):
    """The training profile's tolerances (runtime.tol); bf16 and f16 get its mixed-precision ones."""
    return tol({"dtype": dtype}, {"mp_any": dtype in ("bf16", "f16")})


def tensor_name(key):
    """'g:fc1.weight' -> 'fc1.weight', 'o:fc1.weight:exp_avg' -> 'fc1.weight (exp_avg)'."""
    kind, rest = key.split(":", 1)
    if kind == "o":
        name, st = rest.rsplit(":", 1)
        return f"{name} ({st})"
    return rest + " (buffer)" if kind == "b" else rest


def owner(key, owners, shape):
    own = owners.get(key.split(":")[1])
    if own is None or tuple(own["tag"].shape) != tuple(shape) or not len(shape):
        return None
    return own


def describe(step, phase, key, r, g, rtol, atol, owners):
    d = dict(step=step, phase=phase, tensor=tensor_name(key), key=key)
    if g is None:
        return dict(d, note="missing from the sharded run")
    if r is None:
        return dict(d, note="present in the sharded run only")
    if tuple(r.shape) != tuple(g.shape):
        return dict(d, note=f"shape {tuple(g.shape)}, single process {tuple(r.shape)}")
    r64, g64 = r.double(), g.double()
    diff = (g64 - r64).abs()
    diff = torch.where(torch.isnan(g64) & torch.isnan(r64), torch.zeros_like(diff), diff.nan_to_num(math.inf))
    excess = diff - (atol + rtol * r64.abs().nan_to_num(0.0))
    i = int(excess.reshape(-1).argmax())
    index = [int(x) for x in torch.unravel_index(torch.tensor(i), r.shape)] if r.dim() else []
    nz = r64.abs() > 0
    rel = (diff[nz] / r64.abs()[nz]).max().item() if nz.any() else math.inf
    d.update(
        max_abs=diff.max().item(),
        max_rel=rel,
        index=index,
        ref=r64.reshape(-1)[i].item(),
        got=g64.reshape(-1)[i].item(),
    )
    own = owner(key, owners, r.shape)
    if own is not None:  # the rank holding the worst element, and every rank holding a differing one
        d.update(
            rank=int(own["tag"][tuple(index)]),
            ranks=sorted({int(x) for x in own["tag"][excess > 0].unique()}),
            replicas=own["replicas"],
        )
    return d


def first_value_diff(step, ref, got, rtol, atol, owners, phase=None):
    bad = {k for k, _ in cmp_states(ref, got, rtol, atol)}
    for k in list(ref) + [k for k in got if k not in ref]:
        if k in bad:
            return describe(step, phase or PHASE_OF[k[0]], k, ref.get(k), got.get(k), rtol, atol, owners)
    return None


def first_rank_diff(step, keys, rank_hashes, phase=None):
    for k in keys:
        for r in range(1, len(rank_hashes)):
            if rank_hashes[r].get(k) != rank_hashes[0].get(k):
                return dict(
                    step=step,
                    phase=phase or PHASE_OF[k[0]],
                    tensor=tensor_name(k),
                    key=k,
                    rank=r,
                    note=f"rank {r}'s full tensor differs from rank 0's",
                )
    return None


def compare_state(step, phase, ref, got, rank_hashes, rtol, atol, owners):
    """A whole state (initial, or just loaded) against the expected one."""
    return first_value_diff(step, ref, got, rtol, atol, owners, phase) or first_rank_diff(
        step, list(got), rank_hashes, phase
    )


def same_float(a, b):
    """Bitwise agreement of two Python floats, with NaN equal to NaN."""
    return a == b or (math.isnan(a) and math.isnan(b))


def scalar_diff(step, phase, name, ref, got, rtol, atol, **extra):
    if math.isclose(ref, got, rel_tol=rtol, abs_tol=atol) or (math.isnan(ref) and math.isnan(got)):
        return None
    d = abs(got - ref)
    return dict(
        step=step,
        phase=phase,
        tensor=name,
        max_abs=d,
        max_rel=d / abs(ref) if ref else math.inf,
        ref=ref,
        got=got,
        **extra,
    )


def compare_step(step, ref, got, rank_steps, rtol, atol, owners):
    """ref: the reference record of this step (train.run_steps); got: rank 0's saved grads and state; rank_steps:
    every rank's summary of the step (global loss, clip norm, tensor hashes)."""
    hs = [r["hashes"] for r in rank_steps]
    local = [r["local_loss"] for r in rank_steps]
    d = scalar_diff(step, "loss", "loss", ref["loss"], rank_steps[0]["loss"], rtol, atol, local=local)
    if d:
        return d
    rg = {"g:" + k: v for k, v in ref["grads"].items()}
    gg = {"g:" + k: v for k, v in got["grads"].items()}
    d = first_value_diff(step, rg, gg, rtol, atol, owners) or first_rank_diff(step, list(gg), hs)
    if d:
        return d
    if ref["gnorm"] is not None:
        d = scalar_diff(step, "clip", "total norm", ref["gnorm"], rank_steps[0]["gnorm"], rtol, atol)
        if d:
            return d
        for r, x in enumerate(rank_steps):
            if not same_float(x["gnorm"], rank_steps[0]["gnorm"]):
                return dict(step=step, phase="clip", tensor="total norm", rank=r, note=f"rank {r} got {x['gnorm']}")
    for phase in ("param", "optim"):
        rs = {k: v for k, v in ref["state"].items() if PHASE_OF[k[0]] == phase}
        gs = {k: v for k, v in got["state"].items() if PHASE_OF[k[0]] == phase}
        d = first_value_diff(step, rs, gs, rtol, atol, owners) or first_rank_diff(step, list(gs), hs)
        if d:
            return d
    return None


def zero_grad_hint(d, rec, atol):
    """A parameter or optimizer-state difference on a parameter whose single-process gradient is zero up to rounding
    (attention key biases, for one): Adam-style optimizers divide by the gradient's own size and turn that noise
    into full-size updates. The verdict stands; the note says how to tell rounding from a bug."""
    if d["phase"] not in ("param", "optim") or "key" not in d:
        return d
    name = d["key"].split(":")[1]
    g = rec["grads"].get(name)
    if g is None or not g.numel() or g.abs().max().item() > atol:
        return d
    m = g.abs().max().item()
    note = (
        f"the single-process gradient of {name} is zero up to rounding (max |grad| {m:.2g}, below atol {atol:g}); "
        "optimizers that normalize by the gradient, such as Adam, scale such noise up to a full update. "
        "Run with --dtype f64 to tell rounding from a bug"
    )
    return dict(d, note=(d["note"] + "; " if d.get("note") else "") + note)


def counts(rec):
    """What one step compares, for the summary line."""
    st = rec["state"]
    return dict(
        grads=len(rec["grads"]),
        params=sum(k[0] in "pb" for k in st),
        optim=sum(k[0] == "o" for k in st),
    )
