# franka_description (Franka Emika Panda)

Unmodified copy of the `franka_description` ROS package (URDF, xacro, visual
`.dae` and collision `.stl` meshes) for the Franka Emika Panda arm and hand.

- Upstream: https://github.com/frankaemika/franka_ros (`franka_description/`)
- License: Apache License 2.0 (`LICENSE` in this folder; declared in `package.xml`)
- Copied from the copy Isaac Sim ships in its URDF importer extension:
  `isaacsim/exts/isaacsim.asset.importer.urdf/data/urdf/robots/franka_description/`
  (Isaac Sim pip install, Python 3.11), on 2026-12-10.

`robots/panda_arm_hand.urdf` is the file the simulator loads. Mesh paths use
`package://franka_description/...`, resolved relative to this folder.
Override the URDF with `SENSOR_SIM_PANDA_URDF`.
