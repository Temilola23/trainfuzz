# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `trainfuzz check SETUP.py`: trains the user's own model (`build_model()`, `make_batch(step)`, `loss_fn(model, batch)`, optional `make_optimizer`, `tp_plan`, `fsdp_units`) under FSDP2, tensor parallel, FSDP2 with tensor parallel, DDP or none, and on one process from the same seed and batches, and compares the loss, gradients, clip norm, parameters, buffers and optimizer state after every step. Reports the first difference with its step, phase, tensor and the ranks whose shards hold it (exit 1), or the rank that raised and where the others wait (exit 2). `--checkpoint K` saves with DCP and loads on another world size or layout. Example setups in `examples/check/`, and setups that reach eleven known bugs (§8, §9, §11, §15, §25, §26, §30, §31, §34, §72, §74) in `examples/check/known_bugs/`, each with a control that matches. Also installed as a `trainfuzz` console script.
- `trainfuzz check` rejects, before any rank starts, a forward pass that draws random numbers and, under data parallelism, a loss that is not a mean over the batch's slices (BatchNorm, sum losses). DDP gets `find_unused_parameters=True` when a parameter gets no gradient. A rank that dies is reported with its signal and phase.
- Python API for `trainfuzz check`: `from trainfuzz.check import check, assert_matches, Result` to run checks from pytest. `check()` accepts a setup path, module name or loaded module; returns a `Result` with status, ok, first_difference, steps and JSON dict. `assert_matches()` raises AssertionError with the full report on mismatch.
- Optional setup functions: if `make_batch(step)` or `loss_fn(model, batch)` are not provided, check generates them from the model structure. Embedding layers trigger token ID batch generation; Linear layers trigger random input generation. Loss defaults to cross-entropy for token models, MSE for regression. Defaults are reported by name.
- Configuration file support: `--config file.toml` or `--config --pyproject` loads settings from a TOML file or `[tool.trainfuzz.check]` section. Supported: `parallel`, `ranks`, `steps`, `dtype`, `clip`, `max_norm`, `seed`, `timeout`, `rtol`, `atol`, `keep`, `tolerance_ignore`, `per_tensor_tol`. CLI flags override config.
- Per-tensor tolerance overrides: `--per-tensor-tol NAME=RTOL/ATOL` and `--tolerance-ignore GLOB` to fine-tune comparison. Tensor names support glob patterns (`*` for any characters). Works per-tensor and in config files.
- Nightly GitHub Actions workflow (`.github/workflows/nightly.yml`): builds image with latest PyTorch nightly CPU wheel daily, runs multirank check tests and known-bug examples, uploads logs on failure.
- `tests/check/`: known-bug recall (`test_check_known.py`), random-setup stress (`stress.py`), mutation testing of check itself (`mutation.py`) and determinism (`determinism.py`); `docs/check.md` gives the measured numbers. Python API tests in `test_check_api.py`.
- C++ edge coverage for the collectives fuzzer: `docker/Dockerfile.cov` builds PyTorch v2.14.0 with SanitizerCoverage in Gloo and c10d, and `--signal cxx` reads the counters in every rank. Guided mode calibrates the harness's own noise at start, re-runs programs with new C++ features twice, and shrinks them before they enter the corpus.

- DTensor generator: a tail group that reaches about 100 more strategy-table ops (torch.special and prims special functions, the rest of the `_foreach` family, CPU fused Adam/AdamW, functional batch-norm variants, prims casts and views, `*_copy` views, fractional pooling with fixed samples, 3-D `grid_sample` and `max_unpool3d`); linalg, broadcasting `linalg.cross`, batched solves, more losses, integer matmul and zero-size reshapes.
- DTensor fuzzer: every HANG and CRASH program is kept in `hangs.jsonl`, up to `--keep-per-sig` per signature.

### Fixed
- DTensor fuzzer: every timeout had the signature `HANG||program timeout` and only the first program per signature was kept, so the `view_groups` hang in VERIFIED.md §19 was always hidden behind the earlier §3 one. A watchdog thread in each rank now reports the stuck DTensor loop (with the `view_groups` branch) or the collective and the ranks missing from it; CPU loops are cut after 5 s instead of the 30 s program timeout. A rank-divergent error that deadlocks in a collective is reported as `RANK_DIVERGENT_ERROR` with its message. The minimiser matches HANG signatures exactly.
- Collectives oracle: gathered list entries whose value the reference cannot know (for example a non-root `reduce` buffer) were compared against `None` and always reported `WRONG_RESULT`. Their dtype and shape are still checked.
- Collectives oracle: `WRONG_RESULT` findings were named after the last call that mentioned the tensor, even one that only read it. They now name the earliest call whose output is wrong, from the reference model's record of which collective last wrote each value.

### Changed
- Renamed from distfuzz to trainfuzz: package, CLI, `TRAINFUZZ_*` environment variables and Docker image names. The old GitHub URL redirects.
- License: Apache License 2.0 (all rights reserved before, MIT before that). NOTICE credits torchtitan, torchtune, accelerate and transformers, whose training setups the training profile models.
- README: key terms, diagrams for the three fuzzers and the finding-to-report pipeline, a guide to reading fuzzer output, and an annotated repository layout.

## [0.1.0] - 2026-09-27

### Added
- `trainfuzz.collectives`: c10d/Gloo collective fuzzer with a single-process reference model, GUARD sentinel oracle, per-rank divergence, persistent rank executor and ddmin minimizer.
- `--fault` mode for the collectives fuzzer: lifecycle and fault ops, kill-survivor oracles, crash history and `replay`.
- `trainfuzz.dtensor`: DTensor differential fuzzer (DTensor vs plain tensors) on 1-D and 2-D meshes.
- `trainfuzz.dcp`: distributed checkpoint fuzzer that reloads checkpoints under a different world size and parallelism.
- `trainfuzz.repro`: syzbot-style repro bundles with reliability runs, release bisection and a static dashboard.
- Plain PyTorch repros for the verified bugs in `examples/repros/`.
- CI: ruff, mypy, host tests on Python 3.10 and 3.12, multi-rank tests in Docker.
