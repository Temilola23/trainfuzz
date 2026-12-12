"""trainfuzz check: does your model train to the same numbers sharded as in one process?"""

from trainfuzz.check.api import Result, assert_matches, check

__all__ = ["check", "assert_matches", "Result"]
