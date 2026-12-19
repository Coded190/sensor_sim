"""The wrist camera rendered with Mitsuba: a polarized (Stokes) scene and path-traced RGB copies.

Each call renders one camera of one frozen snapshot: ``polarization`` returns
the Stokes film, anything else returns RGB plus depth and albedo AOVs (and
shading normals for the approximate stack). Stereo eyes are the same camera shifted by
``offset``.
"""

from __future__ import annotations

import gc
import json
import threading
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from sensor_sim.paths import cache_root, data_root
from sensor_sim.sensors.base import POLICY_IMAGE
from sensor_sim.utils.events import event_line
from sensor_sim.utils.profiler import span

CHEAP_MAX_DEPTH = 2
"""Cheap approximate tier: emitter plus one bounce, i.e. direct light only (Mitsuba's max_depth 2)."""
CHEAP_SPP = 4
"""Cheap approximate tier: samples per pixel before the OptiX denoiser."""


def render_seed(base: int, physics_step: int, *, right_eye: bool = False) -> int:
    """Monte Carlo seed of one render: new noise at every snapshot, and its own noise for the right eye.

    With one seed for both eyes, pixel (x, y) draws the same random numbers left
    and right. Stereo matching then sees the noise as texture at zero disparity.
    """
    if right_eye:
        return int(np.random.SeedSequence([base, physics_step, 1]).generate_state(1)[0])
    if base:
        return int(np.random.SeedSequence([base, physics_step]).generate_state(1)[0])
    return physics_step


def _is_right_eye(packet: dict, offset) -> bool:
    """The right eye is on the image's right side, hand -Y (``emulated.stereo_offsets``)."""
    if offset is None:
        return False
    if "stereo_axis" in packet:
        return float(np.dot(offset, packet["stereo_axis"])) > 0
    axis = np.asarray(packet["hand_pose"], dtype=np.float64)[:3, 1]
    return float(np.dot(np.asarray(offset, dtype=np.float64).reshape(3), axis)) < 0.0


class MitsubaWrist:
    """Stokes scene plus a path-traced copy. Each camera is a separate render."""

    light_scale: Callable[[int], float] | None = None
    film_control: dict | None = None
    retarder: bool = False
    save_stokes: bool = True
    analyzer_gain: int = 0

    def __init__(
        self,
        scene: str,
        spp: int,
        *,
        frames_dir: Path | None = None,
        seed: int = 0,
        stereo_policy_res: bool = False,
        stereo_shared_film: bool = False,
        film_px: int | None = None,
        challenge: str = "",
        room_colors: bool = False,
        max_depth: int = 0,
        room_material: str = "pplastic",
        approximate_render: str = "matched",
        arm_material: str = "pplastic",
    ) -> None:
        from sensor_sim.scenes.bundle import bundle_dir, write_triangle_ply
        from sensor_sim.scenes.challenges import (
            dim_lighting,
            light_transition,
            material_challenge,
            require_challenge,
            surface_bsdf,
        )
        from sensor_sim.scenes.goal_outline import GOAL_OUTLINE_COLOR, goal_outline
        from sensor_sim.scenes.layout import load_setup_tee, write_centered_obj
        from sensor_sim.scenes.lighting import apply_lighting, load_lighting
        from sensor_sim.scenes.placement import placement_path
        from sensor_sim.sensors.mitsuba.backend import (
            apply_snapshot,
            enable_distance_aov,
            install_tee_mesh,
            load_kitchen_scene,
            render_itof_phasor,
            render_itof_samples,
            render_rgb_products,
            render_wrist_products,
            rgb_integrator,
            scene_materials,
        )

        self.stereo_policy_res = bool(stereo_policy_res)
        self.stereo_shared_film = bool(stereo_shared_film)
        self.film_px = None if film_px is None else int(film_px)
        from sensor_sim.scenes.reduced import CELLS, WIDTH, configure_raised

        require_challenge(challenge)
        self.analyzer_gain = 0
        self.room_material = room_material
        self.arm_material = arm_material
        # Sub-pixel samples per axis of the physical iToF render (render_itof_samples); 0 renders none.
        self.itof_subpixels = 0
        self.raised_view = challenge.split("-")[-1] if challenge in CELLS else ""
        self.light_scale = light_transition if challenge == "light-transition" else None
        bundle = bundle_dir(data_root(), scene)
        self.scene = load_kitchen_scene(
            bundle,
            bundle / "geometry",
            [],
            room_colors=room_colors,
            room_material=room_material,
            arm_material=arm_material,
        )
        enable_distance_aov(self.scene)
        tee = load_setup_tee(data_root(), scene)
        self.retarder = challenge.startswith("retarder-control-")
        self.film_control = tee if challenge.startswith("film-control-") else None
        mesh_digest = sha256(tee["vertices"].tobytes() + repr(tee["faces"]).encode()).hexdigest()
        obj = write_centered_obj(tee, cache_root() / "tee" / f"{scene}-{mesh_digest}.obj")
        tee_bsdf = material_challenge(challenge) or scene_materials(bundle)["tee"]
        if challenge == "camouflage":
            placement = json.loads(placement_path(scene).read_text(encoding="utf-8"))
            support = placement["support_snap"]["t_position_m"]
            surface = np.array([*placement["t_position_m"][:2], support["surface_z_m"]])
            tee_bsdf = surface_bsdf(self.scene, support["mesh"], surface)
        install_tee_mesh(self.scene, obj, tee_bsdf)
        self.rgb_scene = load_kitchen_scene(
            bundle,
            bundle / "geometry",
            [],
            room_colors=room_colors,
            room_material=room_material,
            arm_material=arm_material,
        )
        install_tee_mesh(self.rgb_scene, obj, tee_bsdf)
        # Second RGB scene so parallel stereo can bind left and right without sharing Mitsuba state.
        self.rgb_scene_right = load_kitchen_scene(
            bundle,
            bundle / "geometry",
            [],
            room_colors=room_colors,
            room_material=room_material,
            arm_material=arm_material,
        )
        install_tee_mesh(self.rgb_scene_right, obj, tee_bsdf)
        # A recorded graph is tied to one integrator and one spp. The approximate stack gets its own loaded
        # scene, so it keeps its replay when its spp differs.
        self.rgb_scene_approximate = load_kitchen_scene(
            bundle,
            bundle / "geometry",
            [],
            room_colors=room_colors,
            room_material=room_material,
            arm_material=arm_material,
        )
        install_tee_mesh(self.rgb_scene_approximate, obj, tee_bsdf)
        # sensors.approximate_render: cheap renders the approximate cameras on their own scene, direct light only.
        self.approximate_render = approximate_render
        self.rgb_scene_cheap: dict | None = None
        if approximate_render == "cheap":
            self.rgb_scene_cheap = load_kitchen_scene(
                bundle,
                bundle / "geometry",
                [],
                room_colors=room_colors,
                room_material=room_material,
                arm_material=arm_material,
            )
            install_tee_mesh(self.rgb_scene_cheap, obj, tee_bsdf)
        room_path = placement_path(scene)
        if room_path.is_file():
            authored = json.loads(room_path.read_text(encoding="utf-8"))
            if challenge in CELLS:
                authored["outline_width_m"] = WIDTH
            self.authored = authored
            outline = goal_outline(authored, tee)
            if outline is not None:
                points = outline["vertices"]
                faces = np.asarray(outline["faces"], dtype=np.int32)
                digest = sha256(points.tobytes() + faces.tobytes()).hexdigest()
                ply = obj.parent / f"{scene}-goal-{digest}.ply"
                if not ply.is_file():
                    with TemporaryDirectory(dir=ply.parent) as directory:
                        temporary = Path(directory) / ply.name
                        write_triangle_ply(temporary, points, faces, np.tile([0.0, 0.0, 1.0], (len(points), 1)))
                        temporary.replace(ply)
                marking = {
                    "type": "ply",
                    "filename": str(ply),
                    "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": GOAL_OUTLINE_COLOR}},
                }
                for render_scene in self.scenes():
                    render_scene["goal_outline"] = marking
        if challenge in CELLS:
            configure_raised(self, challenge)
        if challenge == "dim":
            lighting = load_lighting(bundle.parent, room_colors)
            if lighting is None:
                raise ValueError(f"reason=dim_needs_lighting scene={scene}; run `sensor-sim scenes light` first")
            for render_scene in self.scenes():
                apply_lighting(render_scene, dim_lighting(lighting))
        reuse = bool(self.scene.get("integrator", {}).get("reuse_graph"))
        # Each scene gets its own dicts: a loaded integrator keeps one recorded graph.
        # Physical iToF, approximate polarization and the event denoiser read normals. The right eye needs none.
        self.rgb_scene["integrator"] = rgb_integrator(reuse, normals=True)
        self.rgb_scene_approximate["integrator"] = rgb_integrator(reuse, normals=True)
        self.rgb_scene_right["integrator"] = rgb_integrator(reuse)
        if self.rgb_scene_cheap is not None:
            self.rgb_scene_cheap["integrator"] = rgb_integrator(reuse, normals=True)
        self.max_depth = int(max_depth)
        for render_scene in self.scenes():
            depth = CHEAP_MAX_DEPTH if render_scene is self.rgb_scene_cheap else self.max_depth
            if not depth:
                continue
            # One depth for every path tracer, however deep the Stokes and AOV wrappers nest it.
            tracers = list(path_tracers(render_scene["integrator"]))
            if len(tracers) != 1:
                raise ValueError(f"reason=path_depth_target tracers={len(tracers)}")
            tracers[0]["max_depth"] = depth
        if self.stereo_policy_res:
            self._policy_res_film(self.rgb_scene)
            self._policy_res_film(self.rgb_scene_right)
            self._policy_res_film(self.rgb_scene_approximate)
            if self.rgb_scene_cheap is not None:
                self._policy_res_film(self.rgb_scene_cheap)
        self.apply = apply_snapshot
        self.render_stokes = render_wrist_products
        self.render_rgb = render_rgb_products
        self.render_itof = render_itof_samples
        self.render_itof_phasor = render_itof_phasor
        self.itof_model = "samples"
        self.itof_frequencies_hz: tuple[float, ...] = (20e6,)
        self.itof_max_depth = 3
        self.itof_spp = 16
        self.spp = int(spp)
        self.seed = seed
        self.folder = Path(frames_dir) if frames_dir is not None else cache_root() / "frames" / scene
        self.folder.mkdir(parents=True, exist_ok=True)
        self._last_rgb_snapshot: dict[int, object] = {}
        self._force_eye = threading.local()
        self._closed = False
        event_line(
            "mitsuba_wrist",
            scene=scene,
            challenge=challenge or "none",
            room_colors=int(room_colors),
            spp=self.spp,
            bundle=str(bundle),
            urdf="panda_arm_hand",
            tee=str(obj),
        )

    def scenes(self) -> tuple[dict, ...]:
        """Every scene this renderer loads: Stokes, RGB, right eye, approximate and (cheap tier) cheap."""
        scenes = (self.scene, self.rgb_scene, self.rgb_scene_right, self.rgb_scene_approximate)
        cheap = getattr(self, "rgb_scene_cheap", None)
        return scenes if cheap is None else (*scenes, cheap)

    def close(self) -> None:
        """Free the loaded scenes. Later sessions in this process record only their own scenes."""
        if self._closed:
            return
        from sensor_sim.sensors.mitsuba.backend import release_scene

        self._closed = True
        for render_scene in self.scenes():
            release_scene(render_scene)
        self._last_rgb_snapshot.clear()
        gc.collect()
        event_line("mitsuba_wrist_close")

    @staticmethod
    def _policy_res_film(scene: dict) -> None:
        """Render RGB and stereo at the policy image size instead of the full film."""
        camera = scene.get("wrist_camera") or scene.get("sensor")
        if not isinstance(camera, dict):
            for value in scene.values():
                if isinstance(value, dict) and value.get("type") in {"perspective", "thinlens"}:
                    camera = value
                    break
        if not isinstance(camera, dict):
            return
        film = camera.setdefault("film", {"type": "hdrfilm"})
        film["width"] = int(POLICY_IMAGE)
        film["height"] = int(POLICY_IMAGE)
        event_line("stereo_policy_res", width=POLICY_IMAGE, height=POLICY_IMAGE)

    def __call__(self, packet: dict, camera: str = "polarization", spp: int | None = None, offset=None) -> dict:
        if self._closed:
            # A render would load the scenes again and nothing would free them.
            raise RuntimeError("reason=wrist_closed")
        snapshot = packet["mitsuba_snapshot"]
        payload = {key: snapshot[key] for key in ("wrist_camera", "link_matrices", "t_matrix")}
        if self.film_control is not None or (self.retarder and camera != "polarization"):
            if camera not in ("rgb", "polarization") or offset is not None:
                raise ValueError("film control only supports physical RGB and polarization")
            # A fixed transform below the table suppresses all T-dependent paths.
            hidden = np.eye(4)
            hidden[:3, 3] = [-2.3, 0.084, -4.0]
            payload["t_matrix"] = hidden.tolist()
        if packet.get("episode_start") is not None:
            from sensor_sim.scenes.goal_outline import goal_transform

            payload["goal_transform"] = goal_transform(self.authored, packet["goal"], packet["goal_yaw"])
        if offset is not None:
            shift = np.asarray(offset, dtype=np.float64).reshape(3)
            camera_pose = payload["wrist_camera"]
            payload["wrist_camera"] = {
                **camera_pose,
                "origin_m": (np.asarray(camera_pose["origin_m"], dtype=np.float64) + shift).tolist(),
                "target_m": (np.asarray(camera_pose["target_m"], dtype=np.float64) + shift).tolist(),
            }
        if self.film_px is not None:
            # Every wrist camera, approximate and physical, renders the same film size.
            wrist = dict(payload["wrist_camera"])
            wrist["width"] = wrist["height"] = self.film_px
            payload["wrist_camera"] = wrist
        elif camera != "polarization" and self.stereo_policy_res:
            wrist = dict(payload["wrist_camera"])
            wrist["width"] = int(POLICY_IMAGE)
            wrist["height"] = int(POLICY_IMAGE)
            payload["wrist_camera"] = wrist
        # ``approximate_rgb`` and ``approximate_intensity`` are the approximate stack's cameras: same view, approximate scene.
        approximate = camera.startswith("approximate_")
        camera = camera.removeprefix("approximate_")
        samples = self.spp if spp is None else int(spp)
        # Events are brightness changes between two renders. New noise in each
        # render would read as change: at 1 spp, 59% of a static frame fired.
        seed_step = 0 if camera == "intensity" else int(packet["physics_step"])
        seed = render_seed(self.seed, seed_step, right_eye=_is_right_eye(packet, offset))
        scale = self.light_scale(int(packet["physics_step"])) if self.light_scale else 1.0
        if camera == "polarization":
            with span("apply_snapshot"):
                self.apply(self.scene, payload)
            path = self.folder / f"{packet['snapshot_id']}-stokes.exr"
            modified = self.film_control is not None or bool(self.analyzer_gain)
            products = self.render_stokes(
                self.scene, path if self.save_stokes and not modified else None, samples, seed
            )
            if self.film_control is not None:
                from sensor_sim.sensors.film_control import encode

                products = encode(products, payload["wrist_camera"], snapshot["t_matrix"], self.film_control)
            if scale != 1.0:
                products["stokes"] *= scale
            if self.analyzer_gain:
                from sensor_sim.sensors.analyzer import noisy_film

                products = dict(products, stokes=noisy_film(products["stokes"], self.analyzer_gain, seed))
            if modified and self.save_stokes:
                # Persist the film read by the policy, including the selected observation model.
                from sensor_sim.sensors.mitsuba.backend import write_stokes

                write_stokes(products["stokes"], path)
            return products
        if camera == "itof" and self.itof_model == "phasor":
            # Physical iToF's phasor render: paths to the illuminator beside the lens, on the RGB scene's centre view.
            with span("apply_snapshot"):
                self.apply(self.rgb_scene, payload)
            self._last_rgb_snapshot[id(self.rgb_scene)] = packet.get("snapshot_id")
            from sensor_sim.sensors.hardware import ITOF_LIGHT_OFFSET_M

            return self.render_itof_phasor(
                self.rgb_scene,
                frequencies_hz=self.itof_frequencies_hz,
                max_depth=self.itof_max_depth,
                spp=self.itof_spp,
                seed=seed,
                light_offset_m=ITOF_LIGHT_OFFSET_M,
            )
        if camera == "itof":
            # Physical iToF's own first-hit samples, on the centre view of the RGB scene.
            if self.itof_subpixels < 1:
                raise ValueError("reason=itof_render_disabled itof_subpixels=0")
            with span("apply_snapshot"):
                self.apply(self.rgb_scene, payload)
            self._last_rgb_snapshot[id(self.rgb_scene)] = packet.get("snapshot_id")
            return self.render_itof(self.rgb_scene, self.itof_subpixels, seed)
        # The right-eye twin scene is used when parallel stereo sets _force_eye.
        eye = getattr(self._force_eye, "value", "left")
        use_right = eye == "right"
        denoise_color = False
        cheap = getattr(self, "rgb_scene_cheap", None)
        rgb_scene: dict
        if use_right:
            rgb_scene = self.rgb_scene_right
        elif approximate and cheap is not None:
            rgb_scene, samples, denoise_color = cheap, CHEAP_SPP, True
        elif approximate or samples != self.spp:
            rgb_scene = self.rgb_scene_approximate
        else:
            rgb_scene = self.rgb_scene
        snap_id = packet.get("snapshot_id")
        if self.stereo_shared_film and self._last_rgb_snapshot.get(id(rgb_scene)) == snap_id and offset is not None:
            # Same snapshot, only the eye moved: rebind the camera without a full mesh update.
            with span("apply_snapshot"):
                self.apply(rgb_scene, payload)
            event_line("stereo_shared_film", snapshot_id=snap_id, eye=eye)
        else:
            with span("apply_snapshot"):
                self.apply(rgb_scene, payload)
            self._last_rgb_snapshot[id(rgb_scene)] = snap_id
        # Only the cheap tier passes denoise_color, so renderers without it (test doubles) keep working.
        extra = {"denoise_color": True} if denoise_color else {}
        products = self.render_rgb(rgb_scene, samples, seed, denoise_intensity=camera == "intensity", **extra)
        if scale != 1.0:
            products["rgb"] *= scale
            products["intensity"] *= scale
        return products


def path_tracers(integrator: dict):
    """Every ``path`` integrator dict inside a nested integrator dict."""
    if integrator.get("type") == "path":
        yield integrator
    for value in integrator.values():
        if isinstance(value, dict):
            yield from path_tracers(value)


def build_session(scene: str, *, spp: int, sensors, seed: int = 0, frames_dir: Path | None = None):
    """A ``SensorSession`` that renders with ``MitsubaWrist``. ``sensors`` is a ``SensorConfig``."""
    from sensor_sim.scenes.bundle import require_bundle
    from sensor_sim.scenes.challenges import DIM_FACTOR, DIM_MAX_E_PER_UNIT
    from sensor_sim.sensors.mitsuba.build import require_reuse_graph
    from sensor_sim.sensors.stream import SensorSession

    require_bundle(data_root(), scene)
    require_reuse_graph()
    wrist = MitsubaWrist(
        scene,
        spp,
        frames_dir=frames_dir,
        seed=seed,
        stereo_policy_res=sensors.stereo_policy_res,
        stereo_shared_film=sensors.stereo_shared_film,
        film_px=sensors.film_px,
        challenge=sensors.challenge,
        room_colors=sensors.room_colors,
        max_depth=sensors.max_depth,
        room_material=sensors.room_material,
        approximate_render=sensors.approximate_render,
        arm_material=sensors.arm_material,
    )
    wrist.save_stokes = sensors.save_stokes
    wrist.analyzer_gain = sensors.analyzer_gain
    wrist.itof_subpixels = sensors.itof_subpixels
    wrist.itof_model = sensors.itof_model
    wrist.itof_frequencies_hz = tuple(float(value) * 1e6 for value in sensors.itof_frequencies_mhz)
    wrist.itof_max_depth = sensors.itof_max_depth
    wrist.itof_spp = sensors.itof_spp
    session = SensorSession(wrist, spp=spp, stereo_parallel=sensors.stereo_parallel)
    session.event_subframes = sensors.event_subframes
    session.event_subframes_max = sensors.event_subframes_max
    session.event_response = sensors.event_response
    session.indirect_itof = sensors.indirect_itof
    session.itof_subpixels = sensors.itof_subpixels
    session.itof_model = sensors.itof_model
    session.itof_frequencies_hz = wrist.itof_frequencies_hz
    session.rectify_stereo = sensors.rectify_stereo
    session.polarization_sensor = sensors.polarization_sensor
    session.imu_model = sensors.imu_model
    session.rgb_exposure_s = float(sensors.rgb_exposure_ms) / 1000.0
    session.rgb_exposure_subframes = sensors.rgb_exposure_subframes
    if sensors.camera_pixels == "sensor":
        from sensor_sim.sensors import hardware

        session.camera.rgb_sensor_width_px = hardware.RGB_SENSOR_WIDTH_PX
        session.camera.polarization_sensor_width_px = hardware.POL_SENSOR_WIDTH_PX
    if sensors.challenge == "dim":
        session.camera.max_e_per_unit = DIM_MAX_E_PER_UNIT
        session.event_light_scale = DIM_FACTOR
    return session
