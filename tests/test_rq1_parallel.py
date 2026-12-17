import sys

import pytest
from scripts.experiments import rq1_parallel as p


def shell(tmp_path, name, code, kind="eval", needs=()):
    out = tmp_path / name
    return p.Job(name, kind, [sys.executable, "-c", code.format(out=str(out))], out.is_file, tuple(needs))


WRITE = "import time; time.sleep(0.05); open({out!r}, 'w').write('x')"


def test_order_limits_and_resume(tmp_path):
    jobs = [shell(tmp_path, f"fit{i}", WRITE, "fit") for i in range(3)]
    jobs += [shell(tmp_path, f"eval{i}", WRITE, needs=[f"fit{i % 3}"]) for i in range(9)]
    (tmp_path / "fit0").write_text("kept")
    p.schedule(jobs, tmp_path / "logs", tmp_path / "r.json", poll=0.01, stagger=0)
    assert all(j.done() for j in jobs)
    assert (tmp_path / "fit0").read_text() == "kept" and jobs[0].attempts == 0


def test_memory_and_slots():
    fit, other = p.Job("f", "fit", [], bool), p.Job("g", "fit", [], bool)
    evals = [p.Job(f"e{i}", "eval", [], bool) for i in range(6)]
    jobs = [fit, other, *evals]
    running = []
    while (job := p.startable(jobs, running, set())) is not None:
        running.append(job)
    assert [j.kind for j in running] == ["fit", "eval", "eval", "eval", "eval"]
    running = []
    while (job := p.startable(evals, running, set())) is not None:
        running.append(job)
    assert len(running) == 5


def test_failure_skips_only_what_needs_it(tmp_path):
    jobs = [
        shell(tmp_path, "bad", "raise SystemExit(1)", "fit"),
        shell(tmp_path, "child", WRITE, needs=["bad"]),
        shell(tmp_path, "grandchild", WRITE, "cpu", needs=["child"]),
        shell(tmp_path, "fine", WRITE),
        shell(tmp_path, "silent", "pass"),
    ]
    with pytest.raises(SystemExit, match="count=4"):
        p.schedule(jobs, tmp_path / "logs", tmp_path / "r.json", poll=0.01, stagger=0)
    assert jobs[3].done() and jobs[0].attempts == p.ATTEMPTS and jobs[4].attempts == p.ATTEMPTS
    assert jobs[1].attempts == jobs[2].attempts == 0


def test_delay_rows():
    assert p.DELAY_ROWS == 240
