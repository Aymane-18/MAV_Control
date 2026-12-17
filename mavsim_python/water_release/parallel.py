"""
parallel
    - run independent cloud-model cases on all the machine's cores.

    The cases of a sweep (one per drop test, per spectrum, per condition) do
    not talk to each other, so they go straight into a process pool. On the
    4-core container this is close to a 4x speed-up; the simulation itself is
    single-threaded NumPy.

    usage:
        from water_release.parallel import run_cases
        results = run_cases(my_function, list_of_kwargs)
"""
import os
from multiprocessing import Pool


def n_workers(reserve=0):
    return max(1, (os.cpu_count() or 1) - reserve)


def _call(args):
    fn, kw = args
    return fn(**kw)


def run_cases(fn, cases, processes=None, chunksize=1, progress=None):
    """fn(**case) for every case, in parallel. Order is preserved.

    fn must be importable in a child process (a module-level function, not a
    lambda or a closure). progress, if given, is called with (done, total)."""
    procs = processes or n_workers()
    if procs == 1 or len(cases) == 1:
        out = []
        for i, c in enumerate(cases):
            out.append(fn(**c))
            if progress:
                progress(i + 1, len(cases))
        return out
    with Pool(procs) as pool:
        out = []
        for i, r in enumerate(pool.imap(_call, [(fn, c) for c in cases], chunksize)):
            out.append(r)
            if progress:
                progress(i + 1, len(cases))
        return out
