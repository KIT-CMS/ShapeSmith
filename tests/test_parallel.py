"""run_jobs: a worker that dies breaks its pool; the unfinished jobs run again in a new pool, a job that kills every
worker is reported as failed after MAX_POOL_RESTARTS."""
import os
from pathlib import Path

from shapesmith import parallel
from shapesmith.parallel import run_jobs


def _job(args):
    """Square the number; `crash`: kill the process (as a C++ abort would) the first time, or every time with 'always'."""
    number, crash, marker = args
    if crash == "always" or (crash == "once" and not Path(marker).exists()):
        Path(marker).touch()
        os._exit(134)
    return number * number


def test_the_jobs_of_a_broken_pool_run_again(tmp_path):
    jobs = [(n, "once" if n == 3 else None, str(tmp_path / "crashed")) for n in range(8)]
    results = {job[0]: (result, error) for job, result, error in run_jobs(_job, jobs, 3)}
    assert (tmp_path / "crashed").exists()  # the worker of job 3 died once
    assert results == {n: (n * n, None) for n in range(8)}


def test_a_job_that_always_kills_its_worker_fails_after_the_restarts(tmp_path, monkeypatch):
    monkeypatch.setattr(parallel, "MAX_POOL_RESTARTS", 2)
    jobs = [(n, "always" if n == 1 else None, str(tmp_path / f"crashed{n}")) for n in range(4)]
    results = {job[0]: (result, error) for job, result, error in run_jobs(_job, jobs, 2)}
    assert set(results) == {0, 1, 2, 3}  # every job reported once
    assert results[1][0] is None and results[1][1] is not None  # the killer fails; a job broken with it in the last pool may too
