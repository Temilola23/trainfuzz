import sys

USAGE = """usage: trainfuzz check SETUP.py [--parallel fsdp2|tp|fsdp2+tp|ddp|none] [--ranks N] [--steps N] [...]
       (or python -m trainfuzz check ...; trainfuzz check --help lists the options)

The fuzzers have their own entry points: python -m trainfuzz.collectives, trainfuzz.dtensor, trainfuzz.dcp,
trainfuzz.compile and trainfuzz.repro."""


def main():
    if len(sys.argv) < 2 or sys.argv[1] != "check":
        sys.exit(USAGE)
    from trainfuzz.check.cli import main as check

    sys.exit(check(sys.argv[2:]))


if __name__ == "__main__":
    main()
