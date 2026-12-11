"""The wrist camera rendered with Mitsuba: a polarized (Stokes) scene and a path-traced RGB copy.

Each call renders one camera of one frozen snapshot: ``polarization`` returns
the Stokes film, anything else returns RGB plus depth and albedo AOVs. Stereo
eyes are the same camera shifted by ``offset``.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from sensor_sim.paths import cache_root, data_root
from sensor_sim.sensors.base import POLICY_IMAGE
from sensor_sim.utils.events import event_line


class MitsubaWrist:
    """Stokes scene plus a path-traced copy. Each camera is a separate render."""

    def __init__(
        self,
        scene: str,
        spp: int,
        *,
        frames_dir: Path | None = None,
        seed: int = 0,
        stereo_policy_res: bool = False,
        stereo_shared_film: bool = False,
    ) -> None:
        from sensor_sim.scenes.bundle import bundle_dir
        from sensor_sim.scenes.layout import load_setup_tee, write_centered_obj
        from sensor_sim.sensors.mitsuba.backend import (
            apply_snapshot,
            enable_distance_aov,
            install_tee_mesh,
            load_kitchen_scene,
            render_rgb_products,
            render_wrist_products,
        )

        self.stereo_policy_res = bool(stereo_policy_res)
        self.stereo_shared_film = bool(stereo_shared_film)
        bundle = bundle_dir(data_root(), scene)
        self.scene = load_kitchen_scene(bundle, bundle / "geometry", [])
        enable_distance_aov(self.scene)
        tee = load_setup_tee(data_root(), scene)
        obj = write_centered_obj(tee, cache_root() / "tee" / f"{scene}.obj")
        install_tee_mesh(self.scene, obj)
        self.rgb_scene = load_kitchen_scene(bundle, bundle / "geometry", [])
        install_tee_mesh(self.rgb_scene, obj)
        # Second RGB scene so parallel stereo can bind left and right without sharing Mitsuba state.
        self.rgb_scene_right = load_kitchen_scene(bundle, bundle / "geometry", [])
        install_tee_mesh(self.rgb_scene_right, obj)
        path_integrator = {"type": "path"}
        integrator = {"type": "aov", "aovs": "depth:depth,albedo:albedo", "integrator": path_integrator}
        if self.scene.get("integrator", {}).get("reuse_graph"):
            integrator["reuse_graph"] = True
        self.rgb_scene["integrator"] = integrator
        self.rgb_scene_right["integrator"] = dict(integrator)
        if self.stereo_policy_res:
            self._policy_res_film(self.rgb_scene)
            self._policy_res_film(self.rgb_scene_right)
        self.apply = apply_snapshot
        self.render_stokes = render_wrist_products
        self.render_rgb = render_rgb_products
        self.spp = int(spp)
        self.seed = seed
        self.folder = Path(frames_dir) if frames_dir is not None else cache_root() / "frames" / scene
        self.folder.mkdir(parents=True, exist_ok=True)
        self._last_rgb_snapshot = None
        self._last_rgb_snapshot_right = None
        self._force_eye = threading.local()
        event_line("mitsuba_wrist", scene=scene, spp=self.spp, bundle=str(bundle), urdf="panda_arm_hand", tee=str(obj))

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
        snapshot = packet["mitsuba_snapshot"]
        payload = {key: snapshot[key] for key in ("wrist_camera", "link_matrices", "t_matrix")}
        if offset is not None:
            shift = np.asarray(offset, dtype=np.float64).reshape(3)
            camera_pose = payload["wrist_camera"]
            payload["wrist_camera"] = {
                **camera_pose,
                "origin_m": (np.asarray(camera_pose["origin_m"], dtype=np.float64) + shift).tolist(),
                "target_m": (np.asarray(camera_pose["target_m"], dtype=np.float64) + shift).tolist(),
            }
        if camera != "polarization" and self.stereo_policy_res:
            wrist = dict(payload["wrist_camera"])
            wrist["width"] = int(POLICY_IMAGE)
            wrist["height"] = int(POLICY_IMAGE)
            payload["wrist_camera"] = wrist
        samples = self.spp if spp is None else int(spp)
        physics_step = int(packet["physics_step"])
        seed = (
            int(np.random.SeedSequence([self.seed, physics_step]).generate_state(1)[0]) if self.seed else physics_step
        )
        if camera == "polarization":
            self.apply(self.scene, payload)
            path = self.folder / f"{packet['snapshot_id']}-stokes.exr"
            return self.render_stokes(self.scene, path, samples, seed)
        # The right-eye twin scene is used when parallel stereo sets _force_eye.
        eye = getattr(self._force_eye, "value", "left")
        use_right = eye == "right"
        rgb_scene = self.rgb_scene_right if use_right else self.rgb_scene
        last_attr = "_last_rgb_snapshot_right" if use_right else "_last_rgb_snapshot"
        snap_id = packet.get("snapshot_id")
        if self.stereo_shared_film and getattr(self, last_attr) == snap_id and offset is not None:
            # Same snapshot, only the eye moved: rebind the camera without a full mesh update.
            self.apply(
                rgb_scene,
                {
                    "wrist_camera": payload["wrist_camera"],
                    "link_matrices": payload["link_matrices"],
                    "t_matrix": payload["t_matrix"],
                },
            )
            event_line("stereo_shared_film", snapshot_id=snap_id, eye=eye)
        else:
            self.apply(rgb_scene, payload)
            setattr(self, last_attr, snap_id)
        return self.render_rgb(rgb_scene, samples, seed)


def build_session(scene: str, *, spp: int, sensors, seed: int = 0, frames_dir: Path | None = None):
    """A ``SensorSession`` that renders with ``MitsubaWrist``. ``sensors`` is a ``SensorConfig``."""
    from sensor_sim.scenes.bundle import require_bundle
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
    )
    return SensorSession(wrist, spp=spp, stereo_parallel=sensors.stereo_parallel)
