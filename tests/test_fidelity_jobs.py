"""The fidelity job runner on CPU-only child processes: static rejection, resume, retries and cancellation."""

import json
import signal
import subprocess
import sys
import time
from argparse import Namespace
from pathlib import Path

import pytest
from scripts.experiments import fidelity_jobs as f

from sensor_sim.training.jobs import weights_hash

PY = sys.executable


def job(name, code, **kw):
    return dict(name=name, kind=kw.pop("kind", "profile"), argv=[PY, "-c", code], **kw)


def plan(*jobs):
    return dict(schema=1, jobs=list(jobs))


def args(**kw):
    return Namespace(**dict(allow_training=False, clear_cancel=False, retries=1, seconds=60, gpu_wait=0) | kw)


def checkpoint(tmp_path, good=True):
    ck = tmp_path / "ck"
    ck.mkdir()
    for name in ("model.pt", "stats.json", "config.json"):
        (ck / name).write_text(name)
    sha = weights_hash(ck) if good else "0" * 64
    (ck / "metrics.json").write_text(json.dumps(dict(weights_sha256=sha)))
    return ck


def test_static_rejections(tmp_path):
    ok = job("a", "pass")
    assert [j["name"] for j in f.validate(plan(ok, job("b", "pass", deps=["a"])))] == ["a", "b"]
    sensor_sim = [PY, "-m", "sensor_sim", "train", "--config", "x"]
    bad = {
        "kind": plan(job("a", "pass", kind="fit")),
        "train": plan(job("a", "pass", kind="train")),
        "collect": plan(job("a", "pass", kind="collect")),
        "subcommand": plan(dict(name="a", kind="evaluate", argv=sensor_sim, checkpoint=str(tmp_path))),
        "script": plan(dict(name="a", kind="profile", argv=[PY, "scripts/experiments/grid.py"])),
        "no checkpoint": plan(dict(name="a", kind="evaluate", argv=[PY, "-m", "sensor_sim", "eval"])),
        "cycle": plan(job("a", "pass", deps=["b"]), job("b", "pass", deps=["a"])),
        "unknown dep": plan(job("a", "pass", deps=["z"])),
        "missing input": plan(job("a", "pass", inputs=[str(tmp_path / "nope")])),
        "missing checkpoint": plan(job("a", "pass", kind="evaluate", checkpoint=str(tmp_path / "none"))),
        "duplicate": plan(ok, ok),
        "field": plan(job("a", "pass", retries=3)),
    }
    for label, p in bad.items():
        with pytest.raises(ValueError):
            f.validate(p)
        assert label
    assert f.validate(plan(job("a", "pass", kind="train")), allow_training=True)
    produced = plan(job("a", "pass", outputs=["x"]), job("b", "pass", deps=["a"], inputs=["x"]))
    assert len(f.validate(produced)) == 2
    good = checkpoint(tmp_path)
    [checked] = f.validate(plan(job("e", "pass", kind="evaluate", checkpoint=str(good))))
    assert checked["weights_sha256"] == weights_hash(good)
    (good / "model.pt").write_text("changed")
    with pytest.raises(ValueError, match="differ"):
        f.validate(plan(job("e", "pass", kind="evaluate", checkpoint=str(good))))
    (good / "model.pt").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        f.validate(plan(job("e", "pass", kind="evaluate", checkpoint=str(good))))


def write(path, text="x"):
    return f"from pathlib import Path; p = Path({str(path)!r}); p.write_text({text!r})"


def test_resume_drift_and_retries(tmp_path):
    out_a, out_b, count = tmp_path / "a.txt", tmp_path / "b.txt", tmp_path / "count"
    tick = f"import os; open({str(count)!r}, 'a').write('1'); "
    p = plan(
        job("a", tick + write(out_a), outputs=[str(out_a)], estimate_s=2),
        job("b", tick + write(out_b), outputs=[str(out_b)], deps=["a"], estimate_s=3),
    )
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(p))
    root = tmp_path / "root"
    f.Runner(path, root, args()).execute()
    summary = json.loads((root / "summary.json").read_text())
    assert summary["estimate_s"] == 5 and summary["actual_s"] > 0 and count.read_text() == "11"
    f.Runner(path, root, args()).execute()
    assert count.read_text() == "11"
    out_a.write_text("changed")
    with pytest.raises(ValueError, match="drift"):
        f.Runner(path, root, args()).execute()
    path.write_text(json.dumps(plan(job("a", "pass"))))
    with pytest.raises(ValueError, match="plan changed"):
        f.Runner(path, root, args()).execute()

    flag = tmp_path / "flag"
    crash_once = (
        f"import os, signal; from pathlib import Path; p = Path({str(flag)!r})\n"
        "if not p.exists(): p.write_text('1'); os.kill(os.getpid(), signal.SIGKILL)\n"
    )
    path.write_text(json.dumps(plan(job("c", crash_once))))
    f.Runner(path, tmp_path / "r2", args()).execute()
    record = json.loads((tmp_path / "r2/done/c.json").read_text())
    assert [a["code"] for a in record["attempts"]] == [-9, 0]
    path.write_text(json.dumps(plan(job("d", "raise SystemExit(3)"))))
    with pytest.raises(RuntimeError, match="exit 3"):
        f.Runner(path, tmp_path / "r3", args()).execute()
    path.write_text(json.dumps(plan(job("t", "import time; time.sleep(30)", timeout_s=1))))
    with pytest.raises(RuntimeError, match="timeout"):
        f.Runner(path, tmp_path / "r4", args()).execute()


def test_cancellation_stops_the_group_and_persists(tmp_path):
    started = tmp_path / "started"
    grandchild = (
        "import subprocess, sys, time; from pathlib import Path\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"Path({str(started)!r}).write_text('1'); time.sleep(60)\n"
    )
    done = tmp_path / "done.txt"
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan(job("slow", grandchild), job("after", write(done), outputs=[str(done)]))))
    root = tmp_path / "root"
    command = [PY, "-m", "scripts.experiments.fidelity_jobs", str(path), str(root), "--execute"]
    driver = subprocess.Popen(command, cwd=Path(__file__).parents[1])
    deadline = time.time() + 30
    while not started.exists() and time.time() < deadline:
        time.sleep(0.2)
    time.sleep(0.5)
    driver.send_signal(signal.SIGTERM)
    assert driver.wait(30) == 130
    record = json.loads((root / "CANCELLED").read_text())
    assert record["job"] == "slow" and record["clean"] and record["remaining_pids"] == []
    assert not done.exists()
    again = subprocess.run(command, cwd=Path(__file__).parents[1], capture_output=True, text=True)
    assert again.returncode != 0 and "cancelled earlier" in again.stderr
    path.write_text(json.dumps(plan(job("slow", "pass"), job("after", write(done), outputs=[str(done)]))))
    (root / "plan.json").unlink()
    f.Runner(path, root, args(clear_cancel=True)).execute()
    assert done.exists() and list(root.glob("CANCELLED.*"))


def test_replaced_checkpoint_and_directory_contents(tmp_path):
    ck = checkpoint(tmp_path)
    path = tmp_path / "plan.json"
    root = tmp_path / "result"
    path.write_text(json.dumps(plan(job("eval", "pass", kind="evaluate", checkpoint=str(ck)))))
    f.Runner(path, root, args()).execute()
    before = f.outputs({"outputs": [str(ck)]})
    (ck / "model.pt").write_text("replacement")
    (ck / "metrics.json").write_text(json.dumps(dict(weights_sha256=weights_hash(ck))))
    assert before != f.outputs({"outputs": [str(ck)]})
    with pytest.raises(ValueError, match="checkpoint drift"):
        f.Runner(path, root, args()).execute()
