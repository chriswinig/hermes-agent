"""Drive the built-in ticker against a temporary store on a virtual clock."""
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from cron import delivery_queue, jobs, scheduler_provider as provider

START = datetime(2026, 1, 1, tzinfo=UTC)


class Clock:
    def __init__(self, end):
        self.elapsed = 0.0
        self.end = end
        self.on_wait = lambda: None

    def now(self):
        return START + timedelta(seconds=self.elapsed)

    def is_set(self):
        return self.elapsed >= self.end

    def wait(self, timeout):
        assert timeout > 0
        self.elapsed += timeout
        self.on_wait()
        return self.is_set()


def drive(monkeypatch, clock, tick, **options):
    timer = SimpleNamespace(monotonic=lambda: clock.elapsed, time=lambda: clock.now().timestamp())
    monkeypatch.setattr(provider, "time", timer)
    monkeypatch.setattr("cron.scheduler_deadlines.time", timer)
    monkeypatch.setattr(jobs, "_hermes_now", clock.now)
    scheduler = provider.InProcessCronScheduler()
    with patch.object(scheduler, "recover_interrupted", return_value=0), \
         patch("cron.scheduler.tick", side_effect=tick), \
         patch("cron.jobs.record_ticker_heartbeat"), patch("cron.jobs.clear_ticker_error"):
        scheduler.start(clock, interval=60, **options)


def stamp(seconds):
    return (START + timedelta(seconds=seconds)).isoformat()


@pytest.mark.parametrize("multiplex", [False, True])
def test_one_start_per_original_slot_across_staggered_jobs(tmp_path, monkeypatch, multiplex):
    """The first slot falls 11s after startup, a 49s delay on a blind minute poll."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    clock = Clock(1200)
    monkeypatch.setattr(jobs, "_hermes_now", clock.now)
    homes = [("a", tmp_path), ("b", tmp_path / "b"), ("off", tmp_path / "off")]
    phases = [11, 11.1, 29, 51]
    targets = [(homes[i % 2][1] if multiplex else tmp_path, p) for i, p in enumerate(phases)]
    if multiplex:
        targets.append((homes[2][1], 1))
    for home, phase in targets:
        with jobs.use_cron_store(home):
            job = jobs.create_job(prompt="poll", schedule="every 1m")
            jobs.update_job(job["id"], {"next_run_at": stamp(phase)})

    starts = []
    alerts = []
    monkeypatch.setattr(delivery_queue, "DELIVERY_DB", tmp_path / "alerts.db")

    def send(job, slot, failure):
        alerts.append(slot)

    def tick(**kwargs):
        for job in jobs.get_due_jobs():
            jid = job["id"]
            jobs.advance_next_runs([jid])
            claim = jobs.claim_job_for_fire(jid, return_job=True)
            assert claim and not jobs.claim_job_for_fire(jid)
            slot = job["_scheduled_instant"]
            starts.append((slot, clock.now()))
            delivery_queue.enqueue(claim["fire_claim"]["by"], {"id": jid}, slot)
            assert jobs.mark_job_run(jid, True, expected_fire_owner=claim["fire_claim"]["by"])
        # Simulate the delivery consumer being unavailable for the first two minutes.
        if clock.elapsed >= 120:
            delivery_queue.drain(send)
        clock.elapsed += 0.15  # a sibling's deadline can pass during dispatch

    options = dict(profile_homes=homes, profile_gate=lambda name, home: name != "off")
    drive(monkeypatch, clock, tick, **(options if multiplex else {}))
    expected = [stamp(60 * n + p) for n in range(20) for p in phases]
    assert sorted(slot for slot, _ in starts) == sorted(expected)
    delivery_queue.drain(send)
    assert sorted(alerts) == sorted(expected)
    lag = [(at - datetime.fromisoformat(slot)).total_seconds() for slot, at in starts]
    assert min(lag) >= 0 and max(lag) < 1


def test_running_worker_restores_an_earlier_deadline_during_sleep(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    clock = Clock(80)
    monkeypatch.setattr(jobs, "_hermes_now", clock.now)
    job = jobs.create_job(prompt="poll", schedule="every 1m")
    jid = job["id"]
    jobs.update_job(jid, {"next_run_at": stamp(-49)})
    starts = []
    owners = []

    def tick(**kwargs):
        for due in jobs.get_due_jobs():
            jobs.advance_next_runs([jid])
            claim = jobs.claim_job_for_fire(jid, return_job=True)
            assert claim and not owners
            owners.append(claim["fire_claim"]["by"])
            starts.append((due["_scheduled_instant"], clock.elapsed))

    def complete():
        if owners and clock.elapsed >= starts[-1][1] + 12:
            assert jobs.mark_job_run(jid, True, expected_fire_owner=owners.pop())

    clock.on_wait = complete
    drive(monkeypatch, clock, tick)
    assert [slot for slot, _ in starts] == [stamp(-49), stamp(11), stamp(71)]
    assert 12 <= starts[1][1] < 14 and 71 <= starts[2][1] < 72
