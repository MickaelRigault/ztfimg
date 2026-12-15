"""Optional timing of the processing steps.

Functions accepting a ``timings`` argument fill it in place with the time spent
in each of their steps, see :func:`timed`. Timing never changes the data.
"""

import contextlib
import time

__all__ = ["timed"]


@contextlib.contextmanager
def timed(timings, step):
    """Add the time spent in the block to ``timings[step]``.

    Parameters
    ----------
    timings: dict or None
        ``{step: [wall, cpu]}`` in seconds, filled in place. Nothing is
        measured when None.
    step: str
        Name of the step. Successive blocks of the same step accumulate (for
        instance over the 4 quadrants of a CCD).

    Notes
    -----
    ``wall`` is the elapsed time (``time.perf_counter``) and ``cpu`` the CPU
    time of the calling thread (``time.thread_time``): the CPU time of threads
    started inside the block (e.g. FFT workers) is not included. With dask
    arrays the blocks only build the task graph: the timings are then
    meaningless.

    Examples
    --------
    >>> timings = {}
    >>> with timed(timings, "overscan"):
    ...     pass
    >>> sorted(timings)
    ['overscan']
    """
    if timings is None:
        yield
        return

    wall, cpu = time.perf_counter(), time.thread_time()
    try:
        yield
    finally:
        total = timings.setdefault(step, [0.0, 0.0])
        total[0] += time.perf_counter() - wall
        total[1] += time.thread_time() - cpu
