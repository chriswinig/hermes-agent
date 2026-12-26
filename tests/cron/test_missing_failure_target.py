"""A missing origin cannot consume the first failure alert's reminder window."""
import pytest

from cron import incidents, jobs, scheduler


@pytest.mark.parametrize("crash", [False, True])
def test_failure_reaches_restored_target_once(tmp_path, monkeypatch, crash):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(scheduler, "_failure_repeat_alert_hours", lambda: 6)
    monkeypatch.setattr(scheduler, "_resolve_delivery_targets", lambda *a, **k: [])
    monkeypatch.setattr(scheduler, "run_job", lambda *a, **k: (False, "raw", "", "source unavailable"))
    notices = []
    job = jobs.create_job(prompt="watch", schedule="every 5m", deliver="origin")

    def send(record, *args, **kwargs):
        if record["deliver"] == "slack:fixture":
            notices.append(record["id"])

    monkeypatch.setattr(scheduler, "_deliver_result", send)

    def fail():
        if crash:
            scheduler._deliver_crash_failure(job, "source unavailable", adapters=None, loop=None)
        else:
            scheduler.run_one_job(dict(job))
            scheduler.drain_delivery_queue(adapters=None, loop=None)

    fail()  # No origin yet.
    first_state = incidents.list_incidents()[0]["state"]
    assert not notices
    job = jobs.update_job(job["id"], {"deliver": "slack:fixture"})
    fail()  # Same signature within the default six-hour cooldown.
    fail()  # A real send should start that cooldown.
    assert notices == [job["id"]]
    assert first_state == "detected"
    assert incidents.list_incidents()[0]["state"] == "alerted"
