"""Interval jobs keep their scheduled phase across tick jitter and worker latency."""

from datetime import UTC, datetime, timedelta

import pytest

from cron import jobs


@pytest.fixture
def clock(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    current = datetime(2026, 1, 1, tzinfo=UTC)
    monkeypatch.setattr(jobs, "_hermes_now", lambda: current)

    def advance(seconds):
        nonlocal current
        current += timedelta(seconds=seconds)
        return current

    return advance


def _fire(jid, advance, runtime):
    # The built-in tick advances before the worker takes its own fire claim.
    jobs.advance_next_runs([jid])
    claimed = jobs.claim_job_for_fire(jid, return_job=True)
    owner = claimed["fire_claim"]["by"]
    assert not jobs.claim_job_for_fire(jid), "an overlapping worker won a second claim"
    advance(runtime)
    assert jobs.mark_job_run(jid, True, expected_fire_owner=owner)


@pytest.mark.parametrize("delay,runtime", [(4, 7), (53, 12)])
def test_work_does_not_cost_an_extra_tick(clock, delay, runtime):
    job = jobs.create_job(prompt="poll", schedule="every 1m")
    first = datetime.fromisoformat(job["next_run_at"])
    clock(60 + delay)
    seen = []
    for _ in range(12):
        due = jobs.get_due_jobs()
        if due:
            seen.append(datetime.fromisoformat(due[0]["_scheduled_instant"]))
            _fire(job["id"], clock, runtime)
            clock(60 - runtime)
        else:
            clock(60)
    assert len(seen) == 12
    assert seen == [first + timedelta(minutes=i) for i in range(12)]


def test_outage_and_overrun_collapse_without_a_burst(clock):
    job = jobs.create_job(prompt="poll", schedule="every 5m")
    clock(60 * 19 + 10)  # 05, 10 and 15 past the hour have elapsed.
    assert len(jobs.get_due_jobs()) == 1
    _fire(job["id"], clock, 60 * 6 + 5)
    assert not jobs.get_due_jobs()
    clock(60 * 4 + 45)  # 00:30, the first slot after the overrun.
    assert len(jobs.get_due_jobs()) == 1
