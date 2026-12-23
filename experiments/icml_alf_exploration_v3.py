"""Development-only exploration priority. Preserve the v5 eligible set and trained modules."""
from contextlib import contextmanager
from time import monotonic

from experiments import icml_alf_trace_v3 as trace

v = trace.v


def prioritize(options):
    # Desired edges first. Inspect a publicly closed container here before travelling.
    return sorted(options, key=lambda pair: (not pair[0], not pair[0] and pair[1].key.operation != "open"))


@contextmanager
def inspection():
    original = v.planning_options

    def ordered(*args, **kwargs):
        return prioritize(original(*args, **kwargs))

    v.planning_options = ordered
    try:
        yield
    finally:
        v.planning_options = original


if __name__ == "__main__":
    import sys
    started = monotonic()
    with inspection():
        if sys.argv[1:] == ["trace"]:
            result, ledger = trace.run()
            trace.emit(result=result, ledger=ledger, seconds=monotonic()-started)
        elif sys.argv[1:] == ["pair"]:
            trace.emit(protocol="development-v3-inspect", ceiling=60)
            book = trace.a.run()
            trace.emit(physical=book, seconds=monotonic()-started)
        else:
            raise ValueError("trace or pair")
