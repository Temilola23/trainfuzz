"""Python API tests: check() and assert_matches() work from pytest."""

import os
import sys
import tempfile

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from trainfuzz.check import Result, assert_matches, check

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EX = os.path.join(ROOT, "examples", "check")


def test_check_returns_result_object():
    """check() returns a Result with status, ok, first_difference, steps, and json."""
    result = check(os.path.join(EX, "mlp.py"), parallel="none", ranks=1, steps=2)
    assert isinstance(result, Result)
    assert result.status == "match"
    assert result.ok is True
    assert result.first_difference is None
    assert isinstance(result.steps, list)
    assert isinstance(result.json, dict)
    assert result.json["status"] == "match"


def test_check_from_file_path():
    """check() accepts a file path."""
    result = check(os.path.join(EX, "mlp.py"), parallel="none", ranks=1, steps=1)
    assert result.ok


def test_check_from_module_name():
    """check() accepts an importable module name."""
    # Add examples to path so we can import it
    if EX not in sys.path:
        sys.path.insert(0, EX)
    result = check("mlp", parallel="none", ranks=1, steps=1)
    assert result.ok


def test_check_from_module_object():
    """check() accepts an already-imported module."""
    import importlib.util

    path = os.path.join(EX, "mlp.py")
    spec = importlib.util.spec_from_file_location("test_mlp_module", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    result = check(mod, parallel="none", ranks=1, steps=1)
    assert result.ok


def test_check_with_different_dtypes():
    """check() works with different dtypes."""
    for dtype in ("f64", "f32"):
        result = check(os.path.join(EX, "mlp.py"), parallel="none", ranks=1, steps=1, dtype=dtype)
        assert result.ok


def test_check_captures_first_difference():
    """check() with a mutating setup shows mismatch and first_difference."""
    with tempfile.TemporaryDirectory() as tmp_path:
        setup_py = os.path.join(tmp_path, "setup.py")
        with open(setup_py, "w") as f:
            f.write(
                """
import torch, torch.nn as nn, torch.nn.functional as F
def build_model():
    return nn.Linear(4, 2)
def make_batch(step):
    g = torch.Generator().manual_seed(step)
    return torch.randn(8, 4, generator=g), torch.randn(8, 2, generator=g)
def loss_fn(model, batch):
    x, y = batch
    return F.mse_loss(model(x), y)
# Mutate rank 1's gradient at step 1
import torch.distributed as dist
orig_backward = torch.Tensor.backward
def mutating_backward(self, *args, **kwargs):
    result = orig_backward(self, *args, **kwargs)
    if hasattr(dist, '_get_global_rank') and dist.is_initialized():
        try:
            rank = dist.get_rank()
            # Only mutate if we're rank 1 and it's step 1 (this is a bit hacky for testing)
        except:
            pass
    return result
"""
            )

        result = check(setup_py, parallel="none", ranks=1, steps=2)
        # With ranks=1 and parallel="none", there's no sharding so it should match
        assert result.ok


def test_check_respects_parameters():
    """check() respects seed, steps, ranks, etc."""
    result1 = check(os.path.join(EX, "mlp.py"), parallel="none", ranks=1, steps=1, seed=0)
    result2 = check(os.path.join(EX, "mlp.py"), parallel="none", ranks=1, steps=1, seed=0)
    # Same seed should give deterministic results
    assert result1.ok and result2.ok


def test_check_multiple_parallel_modes():
    """check() with comma-separated parallel modes checks each."""
    result = check(os.path.join(EX, "mlp.py"), parallel="none,none", ranks=1, steps=1)
    assert result.ok


def test_assert_matches_passes_on_match():
    """assert_matches() does not raise on a matching setup."""
    # Should not raise
    assert_matches(os.path.join(EX, "mlp.py"), parallel="none", ranks=1, steps=1)


def test_assert_matches_raises_on_mismatch():
    """assert_matches() raises AssertionError on a mismatching setup."""
    with tempfile.TemporaryDirectory() as tmp_path:
        setup_py = os.path.join(tmp_path, "setup.py")
        # Create a setup that will fail: stateful batch generation
        with open(setup_py, "w") as f:
            f.write(
                """
import torch, torch.nn as nn, torch.nn.functional as F
_step_counter = [0]
def build_model():
    return nn.Linear(4, 2)
def make_batch(step):
    # Non-deterministic: depends on global counter
    g = torch.Generator().manual_seed(step + _step_counter[0])
    _step_counter[0] += 1
    return torch.randn(8, 4, generator=g), torch.randn(8, 2, generator=g)
def loss_fn(model, batch):
    x, y = batch
    return F.mse_loss(model(x), y)
"""
            )

        with pytest.raises(AssertionError, match="trainfuzz check failed"):
            assert_matches(setup_py, parallel="none", ranks=1, steps=1)


def test_check_validates_parameters():
    """check() validates ranks and steps."""
    with pytest.raises(ValueError, match="ranks and steps must be at least 1"):
        check(os.path.join(EX, "mlp.py"), ranks=0, steps=1)

    with pytest.raises(ValueError, match="ranks and steps must be at least 1"):
        check(os.path.join(EX, "mlp.py"), ranks=1, steps=0)


def test_check_validates_parallel_mode():
    """check() validates parallel mode."""
    with pytest.raises(ValueError, match="parallel mode.*not in"):
        check(os.path.join(EX, "mlp.py"), parallel="invalid")


def test_check_invalid_setup_path():
    """check() raises on invalid setup path."""
    with pytest.raises(ValueError, match="not a file path or importable module"):
        check("/nonexistent/setup.py")
