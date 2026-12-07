"""Compare a sharded run with the single-process run and describe the first difference.

Within a step the order is loss, gradients (before clipping), the clip's total norm, parameters and buffers after
the optimizer step, then optimizer state. Within a phase tensors come in model order. A difference is either a
value of rank 0's full tensor outside the tolerance, or another rank whose full tensor is not bitwise equal to rank
0's (every rank's full_tensor() should return the same bytes)."""

import fnmatch
import math

import torch

from trainfuzz.dcp.runtime import tol

PHASE_OF = {"g": "grad", "p": "param", "b": "param", "o": "optim"}


def tolerance(dtype):
    """The training profile's tolerances (runtime.tol); bf16 and f16 get its mixed-precision ones."""
    return tol({"dtype": dtype}, {"mp_any": dtype in ("bf16", "f16")})


def parse_per_tensor_tol(tol_specs: list[str] | None) -> dict[str, tuple[float, float]]:
    """Parse per-tensor tolerance overrides: ['name=rtol/atol', ...] -> {name: (rtol, atol)}."""
    if not tol_specs:
        return {}
    result = {}
    for spec in tol_specs:
        if "=" not in spec or "/" not in spec:
            raise ValueError(f"per-tensor tolerance format: NAME=RTOL/ATOL, got {spec}")
        name, tols = spec.split("=", 1)
        rtol_str, atol_str = tols.split("/", 1)
        try:
            result[name.strip()] = (float(rtol_str), float(atol_str))
        except ValueError as e:
            raise ValueError(f"per-tensor tolerance: could not parse {tols} as RTOL/ATOL") from e
    return result


def should_ignore_tensor(key: str, ignore_globs: list[str] | None) -> bool:
    """Check if a tensor key matches any ignore glob pattern."""
    if not ignore_globs:
        return False
    tensor_name = tensor_name_from_key(key)
    return any(fnmatch.fnmatch(tensor_name, pattern) for pattern in ignore_globs)


def tensor_name_from_key(key: str) -> str:
    """Extract tensor name from a key, without the phase prefix."""
    kind, rest = key.split(":", 1)
    if kind == "o":
        name, st = rest.rsplit(":", 1)
        return name
    elif kind == "b":
        return rest
    else:  # 'g' or 'p'
        return rest


def get_tolerance_for_tensor(key: str, rtol: float, atol: float,
                            per_tensor_tol: dict[str, tuple[float, float]] | None) -> tuple[float, float]:
    """Get the tolerance for a specific tensor, considering per-tensor overrides."""
    if not per_tensor_tol:
        return rtol, atol
    # Try to match tensor name with per-tensor tolerances
    tensor_name = tensor_name_from_key(key)
    for pattern, (p_rtol, p_atol) in per_tensor_tol.items():
        if fnmatch.fnmatch(tensor_name, pattern):
            return p_rtol, p_atol
    return rtol, atol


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


def first_value_diff(step, ref, got, rtol, atol, owners, phase=None,
                    ignore_globs=None, per_tensor_tol=None):
    # Iterate through tensors and find the first one with a difference
    for k in list(ref) + [k for k in got if k not in ref]:
        if should_ignore_tensor(k, ignore_globs):
            continue
        tensor_rtol, tensor_atol = get_tolerance_for_tensor(k, rtol, atol, per_tensor_tol)
        # Check if this tensor has a difference by using cmp_states-like logic
        ref_val = ref.get(k)
        got_val = got.get(k)
        # Quick checks for missing/shape mismatch
        if ref_val is None or got_val is None or tuple(ref_val.shape) != tuple(got_val.shape):
            # These are always differences
            return describe(step, phase or PHASE_OF[k[0]], k, ref_val, got_val, tensor_rtol, tensor_atol, owners)
        # Check if values are outside tolerance
        ref64, got64 = ref_val.double(), got_val.double()
        diff = (got64 - ref64).abs()
        diff = torch.where(torch.isnan(got64) & torch.isnan(ref64), torch.zeros_like(diff), diff.nan_to_num(math.inf))
        excess = diff - (tensor_atol + tensor_rtol * ref64.abs().nan_to_num(0.0))
        if excess.max() > 0:
            # This tensor has a value outside the tolerance
            return describe(step, phase or PHASE_OF[k[0]], k, ref_val, got_val, tensor_rtol, tensor_atol, owners)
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


def compare_state(step, phase, ref, got, rank_hashes, rtol, atol, owners,
                 ignore_globs=None, per_tensor_tol=None):
    """A whole state (initial, or just loaded) against the expected one."""
    return first_value_diff(step, ref, got, rtol, atol, owners, phase,
                           ignore_globs=ignore_globs, per_tensor_tol=per_tensor_tol) or first_rank_diff(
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


def compare_step(step, ref, got, rank_steps, rtol, atol, owners,
                ignore_globs=None, per_tensor_tol=None):
    """ref: the reference record of this step (train.run_steps); got: rank 0's saved grads and state; rank_steps:
    every rank's summary of the step (global loss, clip norm, tensor hashes)."""
    hs = [r["hashes"] for r in rank_steps]
    local = [r["local_loss"] for r in rank_steps]
    d = scalar_diff(step, "loss", "loss", ref["loss"], rank_steps[0]["loss"], rtol, atol, local=local)
    if d:
        return d
    rg = {"g:" + k: v for k, v in ref["grads"].items()}
    gg = {"g:" + k: v for k, v in got["grads"].items()}
    d = first_value_diff(step, rg, gg, rtol, atol, owners,
                        ignore_globs=ignore_globs, per_tensor_tol=per_tensor_tol) or first_rank_diff(step, list(gg), hs)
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
        d = (
            first_value_diff(step, rs, gs, rtol, atol, owners,
                            ignore_globs=ignore_globs, per_tensor_tol=per_tensor_tol)
            or first_rank_diff(step, list(gs), hs)
        )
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
