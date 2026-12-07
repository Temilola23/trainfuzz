"""Python API for trainfuzz check: use check() and assert_matches() from pytest tests."""

import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, Optional, Union

from trainfuzz.check.cli import EXIT, run_check as _run_check


@dataclass
class Result:
    """Result of a check run. Access the status and details of a training verification."""

    status: str
    ok: bool
    first_difference: Optional[Dict[str, Any]]
    steps: list
    json: Dict[str, Any]

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Result":
        """Construct Result from run_check output."""
        status = d.get("status")
        return Result(
            status=status,
            ok=status == "match",
            first_difference=d.get("diff"),
            steps=d.get("steps", []),
            json=d,
        )


def _load_setup_module(setup: Union[str, type]) -> Any:
    """Load setup as a module from a path string, module name, or module object.

    setup: path to .py file, dotted module name, or an already-imported module.
    """
    if isinstance(setup, str):
        if os.path.isfile(setup):
            # It's a file path
            setup = os.path.abspath(setup)
            d = os.path.dirname(setup)
            if d not in sys.path:
                sys.path.insert(0, d)
            spec = importlib.util.spec_from_file_location("trainfuzz_setup_api", setup)
            if spec is None or spec.loader is None:
                raise ValueError(f"Cannot load setup from {setup}")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
        else:
            # Try as a module name
            try:
                return importlib.import_module(setup)
            except ImportError as e:
                raise ValueError(
                    f"setup '{setup}' is not a file path or importable module: {e}"
                ) from e
    else:
        # Already a module or module-like object
        return setup


def check(
    setup: Union[str, type],
    parallel: str = "fsdp2",
    ranks: int = 2,
    steps: int = 3,
    dtype: str = "f64",
    clip: Optional[float] = None,
    max_norm: float = 1.0,
    rtol: Optional[float] = None,
    atol: Optional[float] = None,
    seed: int = 0,
    timeout: float = 300,
    **options: Any,
) -> Result:
    """Run trainfuzz check as a Python function: train a model sharded and in one process, compare every step.

    Args:
        setup: path to setup.py file, importable module name, or a loaded module with build_model(), make_batch(step),
            and loss_fn(model, batch)
        parallel: "fsdp2", "tp", "fsdp2+tp", "ddp" or "none"; comma-separated to check each in turn
        ranks: number of ranks to shard across (default 2)
        steps: optimizer steps (default 3)
        dtype: "f64", "f32" or "bf16" (default f64)
        clip: clip_grad_norm_ before every step, or None to skip
        max_norm: max_norm of clip (default 1.0)
        rtol: relative tolerance (default by dtype)
        atol: absolute tolerance (default by dtype)
        seed: torch.manual_seed before build_model() (default 0)
        timeout: seconds before a run counts as hung (default 300)
        **options: any other run_check arguments (tp, checkpoint, load_ranks, etc.)

    Returns:
        Result with status ("match", "mismatch", "error", "bad_setup"), ok boolean, first_difference dict,
        steps list, and the full JSON result dict.

    Raises:
        ValueError if setup cannot be loaded or the configuration is invalid.

    Example:
        >>> result = check("setup.py", parallel="fsdp2", ranks=4, steps=10)
        >>> assert result.ok, f"Training diverged: {result.first_difference}"
    """
    # Normalize parallel to a list
    pars = parallel.split(",")

    # Determine setup path for run_check (needs to be a file path, not a module)
    if isinstance(setup, str) and os.path.isfile(setup):
        setup_path = setup
    else:
        # For module objects or module names, convert to file path
        setup_module = _load_setup_module(setup)
        if hasattr(setup_module, "__file__") and setup_module.__file__:
            setup_path = setup_module.__file__
        else:
            raise ValueError("Cannot determine file path for setup module")

    # Validate configuration
    if ranks < 1 or steps < 1:
        raise ValueError("ranks and steps must be at least 1")

    # Build configuration dict for run_check
    cfg = {
        "setup": setup_path,
        "par": None,  # will be set per parallel mode
        "ranks": ranks,
        "steps": steps,
        "dtype": dtype,
        "clip": clip,
        "max_norm": max_norm,
        "rtol": rtol,
        "atol": atol,
        "seed": seed,
        "timeout": timeout,
        "checkpoint": None,
        "load_ranks": None,
        "load_parallel": None,
        "tp": options.get("tp", 2),
        "keep": False,
        **options,
    }

    # Run check for each parallel mode
    worst_result = None
    for par in pars:
        if par not in ("fsdp2", "tp", "fsdp2+tp", "ddp", "none"):
            raise ValueError(f"parallel mode '{par}' not in fsdp2, tp, fsdp2+tp, ddp, none")
        c = {**cfg, "par": par}
        result_dict = _run_check(c)
        result = Result.from_dict(result_dict)

        # Keep the worst result
        if worst_result is None or EXIT[result.status] > EXIT[worst_result.status]:
            worst_result = result

        # Return on first failure when checking a single mode
        if len(pars) == 1:
            return result

    return worst_result or Result.from_dict({"status": "match", "steps": []})


def assert_matches(
    setup: Union[str, type],
    parallel: str = "fsdp2",
    ranks: int = 2,
    steps: int = 3,
    dtype: str = "f64",
    **options: Any,
) -> None:
    """Assert that a setup trains the same sharded as in one process.

    Raises AssertionError with check's report if training diverges or a rank crashes.

    Args:
        setup: path to setup.py file, importable module name, or loaded module
        parallel: parallel mode(s) to check
        ranks: number of ranks
        steps: optimizer steps
        dtype: data type
        **options: any other arguments for check()

    Example:
        >>> assert_matches("setup.py", parallel="fsdp2", ranks=4)
    """
    result = check(setup, parallel=parallel, ranks=ranks, steps=steps, dtype=dtype, **options)
    if not result.ok:
        from trainfuzz.check.cli import report

        lines = report(result.json, {"steps": steps})
        msg = "\n".join(lines)
        raise AssertionError(f"trainfuzz check failed:\n{msg}")
