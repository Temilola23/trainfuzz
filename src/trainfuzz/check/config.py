"""Option defaults for trainfuzz check from a TOML file."""

import sys

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


def load_config(path, options):
    """The [tool.trainfuzz.check] table of PATH if it has a [tool] table (pyproject.toml), else the whole file,
    as argparse defaults: scalars become strings so they go through the same type checks as flags."""
    with open(path, "rb") as f:
        data = tomllib.load(f)
    if "tool" in data:
        data = data["tool"].get("trainfuzz", {}).get("check", {})
    out = {}
    for key, value in data.items():
        dest = key.replace("-", "_")
        if dest not in options:
            raise ValueError(f"unknown option {key!r}; known: {', '.join(sorted(options))}")
        if isinstance(value, list):
            out[dest] = [str(v) for v in value]
        elif isinstance(value, bool):
            out[dest] = value
        else:
            out[dest] = str(value)
    return out
