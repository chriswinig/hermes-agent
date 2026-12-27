"""Read-only wake hints for the built-in ticker. Only tick() may decide what to fire."""
from __future__ import annotations

import contextlib
import logging
import time

logger = logging.getLogger(__name__)


class TickDeadlines:
    """One cycle's eligible profiles. An earlier wake can only request a normal scan."""

    def __init__(self):
        # Include deadlines crossed while scanning/dispatching. A persistently
        # overdue, blocked record must not cause an endless immediate retry.
        self.since = time.time()
        self.earliest = float("inf")
        self.watching = {}

    def observe(self, home=None):
        """Read an atomic snapshot inside the served profile, without repair or writes."""
        from cron import jobs

        try:
            path = jobs._current_cron_store().jobs_file
            stamp = jobs._jobs_file_stamp(path)
            for job in jobs._peek_jobs_unlocked() or ():
                if not isinstance(job, dict) or not jobs.is_job_runnable(job):
                    continue
                if job.get("pending_slot") or job.get("fire_claim"):
                    # Dispatch advances next_run_at provisionally. A worker can
                    # restore an earlier anchored slot when it finishes.
                    self.watching[home] = (path, stamp)
                due = jobs._parse_aware(job.get("next_run_at"))
                if due is None:
                    continue
                instant = due.timestamp()
                if instant <= self.since:
                    # An earlier tick may have skipped this slot while its
                    # predecessor still held the claim. React to completion
                    # once, even if another profile woke us in between.
                    finished = jobs._parse_aware(job.get("last_run_at"))
                    if finished is None or not self.since < finished.timestamp() <= time.time():
                        continue
                self.earliest = min(self.earliest, instant)
        except Exception:
            logger.debug("Cron wake hint unavailable", exc_info=True)

    def wait(self, stop_event, fallback, now):
        """Bound the normal monotonic deadline without moving it later."""
        from cron.jobs import _jobs_file_stamp
        from cron.scheduler_provider import _profile_cron_scope

        while True:
            # Convert wall time only for the remaining delay. Bound catch-up
            # scans even if a deadline passed during a slow dispatch.
            wake = min(fallback, now + max(0.1, self.earliest - time.time()))
            delay = max(0.0, wake - now)
            if not self.watching or delay <= 1:
                stop_event.wait(delay)
                return wake
            if stop_event.wait(1):
                return wake
            # Only stat stores with work in flight. Parse again only on a
            # replacement, without running a full scan or touching the ledger.
            for home, (path, stamp) in list(self.watching.items()):
                try:
                    scope = _profile_cron_scope(home) if home is not None else contextlib.nullcontext()
                    with scope:
                        if _jobs_file_stamp(path) != stamp:
                            del self.watching[home]
                            self.observe(home)
                except Exception:
                    self.watching.pop(home, None)
                    logger.debug("Cron wake refresh unavailable", exc_info=True)
            now = time.monotonic()
