"""Solve-scoped SCIP processes with a fresh native model per endpoint."""

from contextvars import ContextVar
from multiprocessing import get_context
import sys
from threading import get_ident


active_workers = ContextVar("scip_workers", default=None)


def _serve(channel):
    from .scip import run_scip_worker

    with channel:
        while True:
            try:
                job = channel.recv()
            except EOFError:
                return
            original = sys.stdout
            try:
                run_scip_worker(*job)
            finally:
                # solve_scip redirects stdout to the per-job progress log.
                log, sys.stdout = sys.stdout, original
                if log is not original:
                    log.close()
            channel.send(0)


class EndpointWorker:
    """Expose job completion to the same monitor as one-shot processes."""

    def __init__(self):
        ctx = get_context("spawn")
        self.channel, child = ctx.Pipe()
        self.process = ctx.Process(target=_serve, args=(child,))
        try:
            self.process.start()
        finally:
            child.close()
        self.sentinel = self.channel
        self.exitcode = 0

    def submit(self, args):
        self.channel.send(args)
        self.exitcode = None

    def is_alive(self):
        if self.exitcode is None and self.channel.poll():
            try:
                self.exitcode = self.channel.recv()
            except (EOFError, OSError):
                self.process.join(timeout=1)
                self.exitcode = self.process.exitcode or -1
        return self.exitcode is None

    def terminate(self):
        if self.is_alive():
            self.process.kill()
            self.process.join()
            self.exitcode = self.process.exitcode or -1

    def join(self):
        # The monitor has either received completion or cancelled this job.
        if self.is_alive():
            raise RuntimeError("Cannot release a running SCIP job")

    def close(self):
        self.channel.close()
        self.process.join(timeout=1)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
        self.process.close()


class WorkerGroup:
    """Each concurrent replication thread can lease one pair of processes."""

    def __init__(self):
        self.workers = {}

    def submit(self, args):
        key = get_ident(), args[1]
        worker = self.workers.get(key)
        if worker is None or worker.exitcode != 0 or not worker.process.is_alive():
            if worker is not None:
                self.workers.pop(key).close()
            worker = self.workers[key] = EndpointWorker()
        worker.submit(args)
        return worker

    def __enter__(self):
        self.token = active_workers.set(self)
        return self

    def __exit__(self, *exc):
        active_workers.reset(self.token)
        for worker in self.workers.values():
            worker.close()
