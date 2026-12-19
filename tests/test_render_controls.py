"""Every sensor setting either reaches the renderer (read back) or is listed with the reason it is not.

The GPU checks render kitchen1 replay states from a trajectory bank. Set SENSOR_SIM_REPLAY_BANK to a bank folder (for
example the RQ1 control17 bank) to run them; without it they skip.
"""

import os
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest

from sensor_sim.config import SensorConfig, load_config
from sensor_sim.sensors.mitsuba.readback import LEGACY_DEPTH, NOT_READ_BACK, READ_BACK, _depths, mismatches
from sensor_sim.sensors.mitsuba.wrist import path_tracers


def test_every_sensor_field_is_classified():
    names = {f.name for f in fields(SensorConfig)}
    assert not set(READ_BACK) & set(NOT_READ_BACK)
    assert set(READ_BACK) | set(NOT_READ_BACK) == names


def test_path_tracers_finds_nested_depth():
    stokes = {"type": "stokes", "integrator": {"type": "aov", "path": {"type": "path", "max_depth": 8}}}
    rgb = {"type": "aov", "aovs": "depth:depth", "integrator": {"type": "path"}}
    assert [t.get("max_depth") for t in path_tracers(stokes)] == [8]
    assert len(list(path_tracers(rgb))) == 1
    assert _depths("PathIntegrator[\n  max_depth = 4294967295,\n  rr_depth = 5") == [-1]
    assert _depths("Stokes[ integrator = AOV[ path = PathIntegrator[ max_depth = 2,") == [2]


def state(sensors, **change):
    depth = {k: [v if sensors.max_depth == 0 else sensors.max_depth] for k, v in LEGACY_DEPTH.items()}
    px = sensors.film_px
    s = dict(
        scenes={
            k: dict(
                variant="cuda_ad_spectral_polarized" if k == "stokes" else "cuda_ad_rgb",
                film=[px, px],
                max_depth=depth[k],
                integrator="x",
                room_bsdfs={"pplastic": 40, "dielectric": 2}
                if sensors.room_material == "pplastic"
                else {"diffuse": 40},
                arm_bsdfs={sensors.arm_material: 11},
            )
            for k in LEGACY_DEPTH
        },
        wrist=dict(
            film_px=px,
            max_depth=sensors.max_depth,
            save_stokes=sensors.save_stokes,
            analyzer_gain=sensors.analyzer_gain,
            room_material=sensors.room_material,
            arm_material=sensors.arm_material,
            approximate_render=sensors.approximate_render,
            stereo_policy_res=False,
            stereo_shared_film=False,
            raised_view="",
            retarder=False,
            light_transition=False,
        ),
        session=dict(
            spp=sensors.spp,
            event_subframes=sensors.event_subframes,
            event_subframes_max=sensors.event_subframes_max,
            event_response=sensors.event_response,
            event_light_scale=0.005 if sensors.challenge == "dim" else 1.0,
            indirect_itof=False,
            itof_subpixels=sensors.itof_subpixels,
            wrist_itof_subpixels=sensors.itof_subpixels,
            itof_model=sensors.itof_model,
            wrist_itof_model=sensors.itof_model,
            itof_frequencies_mhz=tuple(f"{float(f):g}" for f in sensors.itof_frequencies_mhz),
            itof_max_depth=sensors.itof_max_depth,
            itof_spp=sensors.itof_spp,
            rectify_stereo=False,
            stereo_parallel=False,
            polarization_sensor=sensors.polarization_sensor,
            imu_model=sensors.imu_model,
            rgb_exposure_ms=float(sensors.rgb_exposure_ms),
            rgb_exposure_subframes=sensors.rgb_exposure_subframes,
        ),
        camera=dict(max_e_per_unit=None, camera_pixels=sensors.camera_pixels),
    )
    for path, value in change.items():
        node = s
        *head, last = path.split("__")
        for part in head:
            node = node[part]
        node[last] = value
    return s


def test_mismatches_catch_silent_fallbacks():
    sensors = load_config(None).sensors
    assert mismatches(state(sensors), sensors) == []
    deep = replace(sensors, max_depth=4)
    assert mismatches(state(deep), deep) == []
    assert any("rgb.max_depth" in e for e in mismatches(state(sensors), deep))
    assert any("film" in e for e in mismatches(state(sensors, scenes__rgb__film=[256, 256]), sensors))
    assert any("spp" in e for e in mismatches(state(sensors, session__spp=64), sensors))
    assert any("analyzer_gain" in e for e in mismatches(state(sensors), replace(sensors, analyzer_gain=10)))
    assert any("itof_subpixels" in e for e in mismatches(state(sensors, session__wrist_itof_subpixels=0), sensors))
    assert any("room_material" in e for e in mismatches(state(sensors), replace(sensors, room_material="diffuse")))
    assert any("camera_pixels" in e for e in mismatches(state(sensors), replace(sensors, camera_pixels="film")))
    assert any("rgb_exposure_ms" in e for e in mismatches(state(sensors, session__rgb_exposure_ms=0.0), sensors))
    matte = state(sensors, scenes__rgb__room_bsdfs={"diffuse": 3, "pplastic": 37})
    assert any("rgb.room_bsdfs" in e for e in mismatches(matte, sensors))
    matte_arm = state(sensors, scenes__rgb__arm_bsdfs={"diffuse": 11})
    assert any("rgb.arm_bsdfs" in e for e in mismatches(matte_arm, sensors))
    ideal = replace(sensors, polarization_sensor="ideal")
    assert any("polarization_sensor" in e for e in mismatches(state(sensors), ideal))
    dim = replace(sensors, challenge="dim")
    assert any("max_e_per_unit" in e for e in mismatches(state(dim), dim))
    assert any("event_light_scale" in e for e in mismatches(state(sensors), dim))
    assert "no loaded scene" in mismatches(dict(state(sensors), scenes={}), sensors)[0]


BANK = os.environ.get("SENSOR_SIM_REPLAY_BANK")
BASE = {}


def render(case, **sensors):
    """Two replay states of the first kept training start, through the same path as fidelity_replay."""
    import json

    from scripts.experiments import fidelity_replay as r

    from sensor_sim.sensors.mitsuba.readback import effective
    from sensor_sim.sensors.mitsuba.wrist import build_session

    bank = Path(BANK)
    meta = json.loads((bank / "bank.json").read_text())
    split = meta["splits"]["train_pool"]
    row = {x["seed"]: x for x in split["attempts"]}[split["kept"][0]]
    states = r.packets(bank, row)[1:3]
    cfg = r.config("left", case)
    cfg = replace(cfg.sensors, **sensors)
    stack = case[2]
    session = build_session("kitchen1", spp=cfg.spp, sensors=cfg)
    try:
        session.begin_episode(row["seed"])
        images = []
        for p in states:
            out = session.measure_pair(p, versions=(stack,), sensors=("rgb", "polarization"))[stack]
            images.append(np.stack([out["policy"]["images"][k] for k in ("rgb", "polarization")]))
        return np.array(images), effective(session), cfg
    finally:
        session.close()


@pytest.mark.parametrize(
    ("case", "sensors", "changes"),
    [
        ([128, 32, "physical", None], {}, None),
        ([128, 32, "physical", 2], {}, "both"),
        ([128, 16, "physical", None], {}, "rgb"),
        ([256, 32, "physical", None], {}, "rgb"),
        ([128, 32, "physical", None], {"analyzer_gain": 40, "polarization_sensor": "ideal"}, "polarization"),
        ([128, 32, "physical", None], {"event_subframes": 4, "indirect_itof": True, "rectify_stereo": True}, None),
        ([128, 32, "approximate", 2], {}, "rgb"),
    ],
)
@pytest.mark.gpu
@pytest.mark.skipif(not BANK, reason="set SENSOR_SIM_REPLAY_BANK")
def test_controls_reach_the_renderer(case, sensors, changes):
    images, effective, cfg = render(case, **sensors)
    assert mismatches(effective, cfg) == [], effective
    if changes is None:
        return
    stack = case[2]
    if stack not in BASE:
        BASE[stack] = render([128, 32, stack, None])[0]
    base = BASE[stack]
    delta = np.abs(images - base).mean((0, 2, 3, 4))
    if changes in ("rgb", "both"):
        assert delta[0] > 1e-4, delta
    if changes in ("polarization", "both"):
        assert delta[1] > 1e-6, delta


@pytest.mark.gpu
@pytest.mark.skipif(not BANK, reason="set SENSOR_SIM_REPLAY_BANK")
def test_mixed_session_variants(tmp_path):
    import gzip
    import json

    from scripts.experiments import fidelity_replay as r

    from sensor_sim.sensors.mitsuba.readback import effective
    from sensor_sim.sensors.mitsuba.wrist import build_session

    bank = Path(BANK)
    split = json.loads((bank / "bank.json").read_text())["splits"]["train_pool"]
    seed = split["kept"][0]
    trace = bank / f"{seed}.json.gz"
    assert r.digest(trace) == next(row["sha256"] for row in split["attempts"] if row["seed"] == seed)
    with gzip.open(trace, "rt") as f:
        packets = json.load(f, object_hook=r.decode)["packets"]
    cfg = r.config("left", [128, 32, "physical", None]).sensors
    session = build_session("kitchen1", spp=32, sensors=cfg, frames_dir=tmp_path)
    try:
        session.begin_episode(seed)
        for packet in packets[:2]:
            session.measure_pair(packet)
        session.render._force_eye.value = "right"
        session.render(session.view_packet(packets[1]), camera="rgb")
        loaded = effective(session)
        assert set(loaded["scenes"]) == set(LEGACY_DEPTH)
        assert not mismatches(loaded, cfg)
        assert {k: v["variant"] for k, v in loaded["scenes"].items()} == {
            "rgb": "cuda_ad_rgb",
            "rgb_approximate": "cuda_ad_rgb",
            "rgb_right": "cuda_ad_rgb",
            "stokes": "cuda_ad_spectral_polarized",
        }
    finally:
        session.close()
