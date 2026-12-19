"""Continuous same-snapshot sensor stream and the per-episode sensor session."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from sensor_sim.envs.timing import CONTROL_TICKS, PHYSICS_DT
from sensor_sim.errors import ClosedLoopError
from sensor_sim.sensors.base import ALL_SENSORS, Sensor
from sensor_sim.sensors.camera_noise import CameraNoise
from sensor_sim.sensors.emulated import _visionsim, visionsim_itof
from sensor_sim.sensors.measurements import finalize_pair, freeze_packet, grab_jobs, job_frames, release_sensors
from sensor_sim.utils.events import event_line
from sensor_sim.utils.profiler import span


@dataclass
class ObsPacket:
    """One complete same-snapshot observation ready for the policy."""

    packet: dict
    pair: dict
    snapshot_id: str
    physics_step: int
    time_s: float
    kick_wall_s: float
    ready_wall_s: float
    produce_s: float
    sensor_seconds: dict = field(default_factory=dict)


@dataclass
class _InFlightSnapshot:
    packet: dict
    versions: tuple[str, ...]
    jobs: list[tuple[str, str, int, np.ndarray | None]]
    rendered: dict = field(default_factory=dict)
    seconds: dict = field(default_factory=dict)
    kick_wall_s: float = 0.0


class SensorStream:
    """Continuous sensing with newest-preferred scheduling and same-snapshot release.

    At most one in-flight snapshot (finish-to-end) and one pending slot (submit replaces).
    Policy always consumes ``latest_complete`` only — never mixed snapshot_ids.
    """

    def __init__(self, session: SensorSession, versions: tuple[str, ...] = ("approximate", "physical")) -> None:
        self.session = session
        self.versions = tuple(versions)
        self._in_flight: _InFlightSnapshot | None = None
        self._pending: dict | None = None
        self._latest: ObsPacket | None = None
        self.dropped_pending = 0
        self.completed = 0

    def submit(self, packet: dict) -> None:
        """Freeze ``packet`` and either start it or replace the pending newest slot."""
        frozen = freeze_packet(self.session.view_packet(packet))
        if self._in_flight is None:
            self._start(frozen)
            return
        if self._pending is not None:
            self.dropped_pending += 1
            event_line(
                "stream_drop_pending",
                dropped=self._pending.get("snapshot_id"),
                keep=frozen.get("snapshot_id"),
            )
        self._pending = frozen
        event_line(
            "stream_submit_pending",
            snapshot_id=frozen.get("snapshot_id"),
            in_flight=self._in_flight.packet.get("snapshot_id"),
        )

    def pump(self, max_grabs: int = 1) -> ObsPacket | None:
        """Progress the in-flight snapshot only. Returns a newly published packet if any."""
        published: ObsPacket | None = None
        grabs = 0
        while self._in_flight is not None and grabs < int(max_grabs):
            if self._in_flight.jobs:
                self._grab_one()
                grabs += 1
            if self._in_flight.jobs:
                break
            published = self._publish()
            self._promote_pending()
        return published

    def latest_complete(self) -> ObsPacket | None:
        return self._latest

    def finish_until_complete(self) -> ObsPacket:
        """Warmup / empty-buffer replan: finish the current in-flight snapshot end-to-end."""
        if self._in_flight is None and self._pending is not None:
            pending = self._pending
            self._pending = None
            self._start(pending)
        if self._in_flight is None:
            if self._latest is not None:
                return self._latest
            raise ClosedLoopError("reason=stream_empty")
        while self._in_flight is not None and self._in_flight.jobs:
            self._grab_one()
        published = self._publish()
        self._promote_pending()
        return published

    def pending_snapshot_id(self) -> str | None:
        if self._pending is None:
            return None
        return str(self._pending.get("snapshot_id"))

    def in_flight_snapshot_id(self) -> str | None:
        if self._in_flight is None:
            return None
        return str(self._in_flight.packet.get("snapshot_id"))

    def _start(self, packet: dict) -> None:
        jobs = grab_jobs(
            packet, spp=self.session.spp, versions=self.versions, itof_subpixels=self.session.itof_render()
        )
        self._in_flight = _InFlightSnapshot(
            packet=packet,
            versions=self.versions,
            jobs=list(jobs),
            kick_wall_s=time.perf_counter(),
        )
        event_line(
            "stream_start",
            snapshot_id=packet.get("snapshot_id"),
            jobs=len(jobs),
            versions=",".join(self.versions),
        )

    def _grab_one(self) -> None:
        assert self._in_flight is not None
        from sensor_sim.utils.timeline import lane_for_sensor_job, timeline

        # Optional stereo speed-up: render left+right of the same version together.
        if (
            getattr(self.session, "stereo_parallel", False)
            and not getattr(self, "_parallel_disabled", False)
            and self._can_parallel_stereo()
        ):
            self._grab_stereo_pair_parallel()
            return
        name, camera, spp, offset = self._in_flight.jobs.pop(0)
        started = time.perf_counter()
        with span("sense", *job_frames(name), spp=int(spp)):
            self._in_flight.rendered[name] = self.session.render(
                self._in_flight.packet, camera=camera, spp=int(spp), offset=offset
            )
        self._in_flight.seconds[name] = time.perf_counter() - started
        recorder = timeline()
        if recorder is not None:
            recorder.add(
                lane_for_sensor_job(name),
                name,
                started,
                started + self._in_flight.seconds[name],
                snapshot_id=self._in_flight.packet.get("snapshot_id"),
                spp=int(spp),
            )
        event_line(
            "sensor_render",
            camera=camera,
            spp=int(spp),
            seconds=self._in_flight.seconds[name],
            name=name,
            snapshot_id=self._in_flight.packet.get("snapshot_id"),
        )

    def _can_parallel_stereo(self) -> bool:
        assert self._in_flight is not None
        if len(self._in_flight.jobs) < 2:
            return False
        left = self._in_flight.jobs[0][0]
        right = self._in_flight.jobs[1][0]
        pairs = {
            ("stereo_left", "stereo_right"),
            ("approximate_stereo_left", "approximate_stereo_right"),
        }
        return (left, right) in pairs

    def _grab_stereo_pair_parallel(self) -> None:
        """Prototype: thread both eyes when Mitsuba calls are independent."""
        assert self._in_flight is not None
        from concurrent.futures import ThreadPoolExecutor

        from sensor_sim.utils.timeline import lane_for_sensor_job, timeline

        left_job = self._in_flight.jobs.pop(0)
        right_job = self._in_flight.jobs.pop(0)
        packet = self._in_flight.packet
        wrist = self.session.render  # MitsubaWrist callable; may expose _force_eye

        def _one(job_and_eye):
            job, eye = job_and_eye
            name, camera, spp, offset = job
            if hasattr(wrist, "_force_eye"):
                wrist._force_eye.value = eye
            started = time.perf_counter()
            try:
                rendered = self.session.render(packet, camera=camera, spp=int(spp), offset=offset)
            finally:
                if hasattr(wrist, "_force_eye"):
                    wrist._force_eye.value = "left"
            return name, rendered, time.perf_counter() - started, started, int(spp)

        started_pair = time.perf_counter()
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(_one, ((left_job, "left"), (right_job, "right"))))
        except Exception as exc:
            # OptiX/Dr.Jit is not thread-safe even with twin scene dicts; fall back.
            event_line(
                "stereo_parallel_failed",
                detail=str(exc)[:200],
                left=left_job[0],
                right=right_job[0],
                snapshot_id=packet.get("snapshot_id"),
            )
            self._in_flight.jobs.insert(0, right_job)
            self._in_flight.jobs.insert(0, left_job)
            self._parallel_disabled = True
            self._grab_one()
            if self._in_flight.jobs and self._in_flight.jobs[0][0] == right_job[0]:
                self._grab_one()
            return
        recorder = timeline()
        for name, rendered, seconds, started, spp in results:
            self._in_flight.rendered[name] = rendered
            self._in_flight.seconds[name] = seconds
            if recorder is not None:
                recorder.add(
                    lane_for_sensor_job(name),
                    name,
                    started,
                    started + seconds,
                    snapshot_id=packet.get("snapshot_id"),
                    spp=spp,
                    parallel=1,
                )
            event_line(
                "sensor_render",
                camera="rgb",
                spp=spp,
                seconds=seconds,
                name=name,
                snapshot_id=packet.get("snapshot_id"),
                parallel=1,
            )
        event_line(
            "stereo_parallel",
            seconds=time.perf_counter() - started_pair,
            left=left_job[0],
            right=right_job[0],
            snapshot_id=packet.get("snapshot_id"),
        )

    def _publish(self) -> ObsPacket:
        assert self._in_flight is not None
        flight = self._in_flight
        from sensor_sim.utils.timeline import timeline

        encode_started = time.perf_counter()
        with span("sense"):
            pair = finalize_pair(
                self.session,
                flight.packet,
                flight.rendered,
                dict(flight.seconds),
                versions=flight.versions,
            )
        ready = time.perf_counter()
        recorder = timeline()
        if recorder is not None:
            # Encodes (VisionSIM, analytic) and the pack run here, on the caller's thread.
            recorder.add(
                "sensor_encode",
                "finalize_pair",
                encode_started,
                ready,
                snapshot_id=flight.packet.get("snapshot_id"),
                versions=",".join(flight.versions),
            )
        sensor_seconds = dict(pair.get("sensor_seconds") or {})
        produce_s = float(max(sensor_seconds.values())) if sensor_seconds else 0.0
        # Same-snapshot sync gate: every modality must share this snapshot_id.
        for version in flight.versions:
            measurements = pair.get(version)
            if measurements is None:
                continue
            released = release_sensors(
                measurements,
                t_start=float(flight.packet["time_s"]) - CONTROL_TICKS * PHYSICS_DT,
                t_end=float(flight.packet["time_s"]),
            )
            if released["observation"] is None:
                raise ClosedLoopError(
                    f"reason=stream_sync_incomplete snapshot={flight.packet.get('snapshot_id')} missing={released.get('missing')}"
                )
        obs = ObsPacket(
            packet=flight.packet,
            pair=pair,
            snapshot_id=str(flight.packet["snapshot_id"]),
            physics_step=int(flight.packet["physics_step"]),
            time_s=float(flight.packet["time_s"]),
            kick_wall_s=float(flight.kick_wall_s),
            ready_wall_s=float(ready),
            produce_s=produce_s,
            sensor_seconds=sensor_seconds,
        )
        self._latest = obs
        self.completed += 1
        event_line(
            "stream_complete",
            snapshot_id=obs.snapshot_id,
            produce_s=obs.produce_s,
            wall_s=obs.ready_wall_s - obs.kick_wall_s,
            completed=self.completed,
        )
        return obs

    def _promote_pending(self) -> None:
        if self._pending is None:
            self._in_flight = None
            return
        pending = self._pending
        self._pending = None
        self._start(pending)


# Second entries of the per-episode SeedSequence for each noisy emulator.
# The camera model uses its own (seed, physics step, eye) sequence.
IMU_STREAM = 2
EVENT_STREAM = 3


class SensorSession:
    """Independent sensor renders. ``render(packet, camera, spp, offset)`` is one simulator call."""

    def __init__(
        self, render, *, itof=None, events=None, imu=None, spp: int = 32, stereo_parallel: bool = False
    ) -> None:
        # 0: adaptive ESIM sub-frames (default since 2026-12-18); 1: one frame per snapshot; K: K uniform frames.
        self.event_subframes = 0
        self.event_subframes_max = 16
        self.event_response = "log"
        # Light scale of the scene (scenes.challenges): the event log floor follows it (methods.event_floor).
        self.event_light_scale = 1.0
        # "bmi088" adds the part's fixed errors and filters (sensors/imu_model.py; build_session's default since
        # 2026-12-18); a bare session keeps VisionSIM noise and bias alone.
        self.imu_model = "visionsim"
        self._imu_errors: dict | None = None
        # build_session sets the configured model (phasor by default); a bare session keeps the sampled model.
        self.itof_model = "samples"
        self.itof_frequencies_hz: tuple[float, ...] = (20e6,)
        self.rectify_stereo = False
        self.indirect_itof = False
        self.polarization_sensor = "dofp"
        # Physical iToF sub-pixel samples per axis (SensorConfig.itof_subpixels). A bare session has no
        # renderer for the ``itof`` camera, so it keeps the pixel-mean model; build_session sets the config value.
        self.itof_subpixels = 0
        self._previous_event_packet: dict | None = None
        self._previous_event_frame: np.ndarray | None = None
        # Physical RGB and stereo exposure (SensorConfig.rgb_exposure_ms); 0 is instant, as a bare session keeps.
        self.rgb_exposure_s = 0.0
        self.rgb_exposure_subframes = 4
        self._previous_exposure_packet: dict | None = None
        self.render = render
        self.spp = int(spp)
        # Opt-in: render both stereo eyes on two threads (falls back if the renderer is not thread-safe).
        self.stereo_parallel = bool(stereo_parallel)
        self.itof = visionsim_itof if itof is None else itof
        self.events = self._live_events if events is None else events
        self.imu = self._live_imu if imu is None else imu
        self.luma: list[np.ndarray] = []
        self.camera = CameraNoise()
        self._seed = 0
        self._imu_rng = np.random.default_rng(np.random.SeedSequence([0, IMU_STREAM]))
        self._emulator = None
        self._bias_acc = None
        self._bias_gyro = None
        self._event_reference: np.ndarray | None = None
        self.extra_sensors: dict[str, Sensor] = {}

    def close(self) -> None:
        """Free the renderer's scenes. Wrap a session in ``contextlib.closing``."""
        close = getattr(self.render, "close", None)
        if close is not None:
            close()

    def begin_episode(self, seed: int = 0) -> None:
        """Drop the event clock, the IMU bias and the camera exposure. Each episode starts at time 0.

        ``seed`` seeds the camera noise, the event emulator and the IMU noise of
        this episode, each from its own ``SeedSequence([seed, stream])``.
        """
        self._previous_event_packet = None
        self._previous_event_frame = None
        self._previous_exposure_packet = None
        self.camera.begin_episode(seed)
        self._seed = int(seed)
        self._imu_rng = np.random.default_rng(np.random.SeedSequence([self._seed, IMU_STREAM]))
        self._imu_errors = None
        if self.imu_model == "bmi088":
            from sensor_sim.sensors.imu_model import draw_errors

            # Its own stream, so the noise draws match a visionsim-model session of the same seed.
            self._imu_errors = draw_errors(np.random.default_rng(np.random.SeedSequence([self._seed, IMU_STREAM, 1])))
        self._emulator = None
        self._bias_acc = None
        self._bias_gyro = None
        self._event_reference = None
        event_line("sensor_episode_reset")

    def itof_render(self) -> int:
        """Nonzero when physical iToF has a render of its own (phasor, or first-hit samples)."""
        return 1 if getattr(self, "itof_model", "samples") == "phasor" else int(self.itof_subpixels)

    def _live_events(self, frame: np.ndarray, stamp: float):
        if self._emulator is None:
            _visionsim()
            from visionsim.emulate.dvs.v2e.emulator import EventEmulator

            from sensor_sim.sensors.methods import event_emulator_settings

            event_seed = int(np.random.SeedSequence([self._seed, EVENT_STREAM]).generate_state(1)[0])
            settings = event_emulator_settings(event_seed, hdr=self.event_response == "log")
            self._emulator = EventEmulator(**settings)
            # Every argument is set here (sensor method audit A4); the line records each value the emulator holds.
            event_line(
                "event_emulator",
                function="visionsim.emulate.dvs.v2e.emulator.EventEmulator.generate_events",
                **{name: getattr(self._emulator, name, None) for name in settings if name != "seed"},
            )
        return self._emulator.generate_events(np.asarray(frame), float(stamp))

    def _live_imu(self, poses: np.ndarray, dt: float):
        _visionsim()
        from visionsim.emulate.imu import emulate_imu

        from sensor_sim.sensors.methods import imu_settings

        readings = list(
            emulate_imu(
                poses,
                dt=float(dt),
                **imu_settings(),
                init_bias_acc=self._bias_acc,
                init_bias_gyro=self._bias_gyro,
                rng=self._imu_rng,
            )
        )
        last = readings[-1]
        self._bias_acc = np.asarray(last["acc_bias"], dtype=np.float64)
        self._bias_gyro = np.asarray(last["gyro_bias"], dtype=np.float64)
        if self.imu_model == "bmi088":
            from sensor_sim.sensors.imu_model import bmi088_output

            acc, gyro = bmi088_output(
                np.stack([np.asarray(r["acc_reading"], dtype=np.float64).reshape(3) for r in readings]),
                np.stack([np.asarray(r["gyro_reading"], dtype=np.float64).reshape(3) for r in readings]),
                float(dt),
                self._imu_errors,
            )
            readings = [dict(r, acc_reading=a, gyro_reading=g) for r, a, g in zip(readings, acc, gyro, strict=True)]
            last = readings[-1]
        event_line(
            "imu_reading",
            function="visionsim.emulate.imu.emulate_imu",
            dt=dt,
            poses=int(len(poses)),
            acc_norm=float(np.linalg.norm(last["acc_reading"])),
        )
        return iter(readings)

    def view_packet(self, packet):
        packet = self._mount(packet)
        if self.rectify_stereo:
            from sensor_sim.sensors.polarization import camera_rays

            axis = camera_rays(packet["mitsuba_snapshot"]["wrist_camera"], 1, 1)[1]
            return dict(packet, stereo_axis=axis)
        return packet

    def _mount(self, packet):
        view = getattr(self.render, "raised_view", "")
        if not view or view == "nominal":
            return packet
        from sensor_sim.scenes.reduced import adjust

        snap = packet["mitsuba_snapshot"]
        return dict(packet, mitsuba_snapshot=dict(snap, wrist_camera=adjust(snap["wrist_camera"], view)))

    def measure_pair(
        self,
        packet: dict,
        versions: tuple[str, ...] = ("approximate", "physical"),
        sensors: tuple[str, ...] = ALL_SENSORS,
    ) -> dict:
        """Each camera and each VisionSIM call is its own timed step.

        ``sensors`` limits the renders and the encoding to those sensors. Every noise draw is seeded by
        the episode and the physics step, or by the sensor's own history, so leaving out other sensors
        changes nothing. ``HISTORY_SENSORS`` must then be measured at every control step.
        """
        packet = self.view_packet(packet)
        seconds: dict[str, float] = {}
        rendered: dict[str, dict] = {}
        jobs = grab_jobs(packet, spp=self.spp, versions=versions, sensors=sensors, itof_subpixels=self.itof_render())
        for name, camera, spp, offset in jobs:
            started = time.perf_counter()
            with span(*job_frames(name), spp=int(spp)):
                rendered[name] = self.render(packet, camera=camera, spp=int(spp), offset=offset)
            seconds[name] = time.perf_counter() - started
            event_line("sensor_render", camera=camera, spp=int(spp), seconds=seconds[name], name=name)
        return finalize_pair(self, packet, rendered, seconds, versions=versions, sensors=sensors)

    def measure(self, packet: dict) -> dict:
        return self.measure_pair(packet)["physical"]


def measure_packet(packet: dict, *, version: str, session: SensorSession | None = None) -> dict:
    """Both versions require the wrist renderer. There is no analytic film."""
    if session is None:
        raise ClosedLoopError("reason=physical_shortcut")
    if version not in ("approximate", "physical"):
        raise ClosedLoopError(f"reason=unknown_version version={version}")
    return session.measure_pair(packet)[version]
