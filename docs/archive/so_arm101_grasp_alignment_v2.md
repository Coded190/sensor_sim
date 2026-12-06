# SO-ARM101 grasp alignment, attempt 2

The servo housing was audited and left enabled. The v1 close was replayed with a stable inward-surface rule. One orientation, `top_1`, reaches an open pose that settles and does not move the can. Closing that pose brings the moving pad onto the can, leaves the fixed pad about 21 mm away, saturates the existing gripper effort, and rotates the can through 5 deg. Bilateral loaded contact was not established. The lift was blocked and was not executed.

Git HEAD at the start of this work is `b830a6e578ef4e5d8fdb9aea7519a805f49cb4f3`. Nothing was committed or pushed. The frozen `pick_can` manifest, the can pose, `start_state_v2`, the gains, the effort limits, the friction, and the contact offsets were left as they were. The v1 reports were not overwritten. New files are under `dataset/task_scene/reports/so_arm101_grasp_alignment_v2/`.

Stage 2 stays `partial`. The v1 attempt stays `failed`. This lift is `blocked`. Stage 5 is `blocked`. A passing stage 5 would require the can bottom to stay at least 10 mm above the table collision surface for 1 s with both pads loaded.

## Servo colliders

The URDF has six servo collision housings. Five use `assets/sts3215_03a_v1.stl` (SHA-256 `a37c871fb502483ab96c256baf457d36f2e97afc9205313d9c5ab275ef941cd0`): `base_link`, `shoulder_link`, `upper_arm_link`, `lower_arm_link`, and `gripper_link` element `sts3215_03a_v1_5` at origin `(0.0077, 0.0001, -0.0234)`, rpy `(-1.5708, 0, 0)`. The wrist housing is a different mesh, `sts3215_03a_no_horn_v1.stl`, on `wrist_link`. `gripper_link` does not move with the gripper joint.

On the stage, each of those six collision prims has `CollisionAPI` enabled and mesh approximation `convexHull`. The rigid ancestor is the link. The contact offset is not authored on the prim, and `PhysxSceneAPI` has no contact-offset attribute. The gripper-link collision vertices match the source STL in the mesh-local frame: the maximum nearest-vertex distance is 0. The same match holds for the other copies of that STL. This is not a unit, scale, or duplicate-mesh error.

The convex hull of the source STL fills concavities. The overfill is the minimum depth of a source vertex behind the outward hull planes, clamped at zero. The maximum is 5.716 mm, and 3342 of 9526 welded vertices sit deeper than 1 mm. The hull has 798 vertices. Matching the vertex bounds does not mean the PhysX shape matches the housing surface.

The replayed contact is not inside that filled volume. Its world point is `(-0.039354, -0.172785, 0.874869)` m. In the gripper link that is `(0.027477, -0.014695, -0.038064)` m. Applying the URDF collision origin puts it at mesh-local `(0.019777, 0.014664, -0.014795)` m, 2.299 mm from the nearest source vertex and 2.276 mm outside the hull. The can-local point is `(-0.001298, 0.009878, 0.029245)` m, on the lid. The header separation is `+2.529` mm, the impulse is 0, and the normal is `(−0.0011, −0.0082, +1.000)`. That is contact-offset proximity at the top of the can. The v1 header at `−4.35` mm was not reproduced: this replay stopped when the gripper effort reached the existing 2.5 N·m limit on the same step as this zero-impulse header. The collider was not modified. A faithful housing stays enabled.

## The 6.7 mm, 12.0 mm, and 0.2 mm gaps

The inward piece is the pad piece whose normal points toward the other pad with alignment at least 0.5, and whose signed separation is the smallest among those pieces. World vertical is not the rule. Signed separation is the GJK witness distance. Positive is a gap. A change is `piece_changed` when the path changes, `transform_changed` when the same path moves, and `same_surface` otherwise.

The v1 report did not store piece paths, so those three numbers cannot be assigned to paths after the fact. The replay of the same commands, with this selector, keeps `pad_piece_moving_252` for steps 0 through 85. Its gap falls smoothly from 14.20 mm to about 11.6 mm, and every one of those steps is `transform_changed`. Step 86 switches to `pad_piece_moving_248` at 12.09 mm. Step 87 switches to `pad_piece_moving_228` at 0.099 mm, with gripper effort `−2.5` N·m. The 12 mm value and the 0.1 mm value are different pieces. The same step's nearest moving piece, of any orientation, is a third distance. The old sequence is the same kind of jump: the reported gap changed because the selected piece changed, and the v1 file does not identify which piece produced 6.7 mm.

The closing direction measured from a `±0.02` rad jaw motion is `(−0.0171, −0.5958, −0.8029)`. The URDF gripper axis, expressed in the live gripper frame, is `(0.9146, 0.4041, −0.0133)`. The angle between them is 104.2 deg. The jaw motion is the tangential direction of the hinge, so it is not parallel to the hinge axis.

`gap_identity.png` shows the selected-piece gap and the nearest-piece gap. `replay_geometry.png` shows the can, both pads, both servo housings, the header, and the closing direction in the world YZ plane.

## Candidates

Each fitting grasp was solved from the saved start state to its own open pre-grasp. The `top_1` arm joints were not reused. `top_0` stayed out. The IK gate is the existing default, 5 mm and 5 deg, with damping 0.05. A solution also needs at least 10% margin on all five arm joints. The open pose is then retreated along the approach, up to 30 mm, until the screened servo and wrist gaps and both pad gaps exceed 5 mm. That 5 mm screen is the value consistent with the replay, which emitted a servo header at 2.5 mm separation and none while the housing was 13 mm away. The scene does not author an offset.

| Grasp | Result | Position error | Margin | Retreat |
| --- | --- | --- | --- | --- |
| `top_1` | geometry pass | 3.6 mm | 0.163 | 30 mm |
| `minus_x_0` | IK not solved | 187 mm | 0 | 0 |
| `minus_x_1` | IK not solved | 245 mm | 0 | 0 |
| `plus_x_0` | IK not solved | 42 mm | 0 | 0 |
| `plus_x_1` | IK not solved | 139 mm | 0 | 0 |
| `minus_y_1` | IK not solved | 354 mm | 0 | 0 |
| `plus_y_1` | IK not solved | 105 mm | 0 | 0 |

The geometric sweep samples the jaw at 0.005 rad. For `top_1` the screened servo clearance stays 39.5 mm, so a 0.002 rad refinement does not change that pass. The screen did not include `wrist_roll_follower_so101_v1.stl`. At the retreated open pose that follower is 7.6 mm from the can, and the inward pad gaps are 0.8 mm and 37.7 mm. A later dynamic settle at that unbalanced pose pushed the can. Iterating a half-step centering shift on the forward kinematics brings the inward gaps to 26.1 mm and 28.2 mm and the follower to 15.1 mm. The live physics gaps at that pose are 21.3 mm and 34.3 mm. The forward-kinematics shift and the live surfaces do not agree to a millimetre. The pose does settle, and over 30 steps at 120 Hz the can does not move.

## Settle, close, and the lift

A further live shift of 7.92 mm in `−Y`, computed from those live gaps, has a local IK solution. The largest arm-joint change from the settled pose is 0.058 rad. Held for 240 steps, `elbow_flex` stays 0.0250 rad from its target. The residuals on the last step are, in joint order, 0.00077, 0.00438, 0.02500, 0.00109, and 0.00058 rad. `shoulder_lift` and `elbow_flex` are at the existing 1.9 N·m effort limit. The can does not move during that hold. The rule is that every arm joint, including `shoulder_lift`, must be within 0.02 rad for three consecutive steps. This pose fails that rule, so it is not closed.

The close uses the pose that did settle. Commands start from the measured gripper joint. The step is 0.005 rad, and 0.002 rad once the measured joint is below 0.55 rad. The next command is issued only after the measurement has stayed within 0.002 rad of the current command for three steps. The closing sign is `−1`.

The moving inward gap falls from 34.3 mm to 0.00004 mm. The fixed inward gap never goes below 21.3 mm, and it is 38.9 mm at the stop. The stop is the can rotating 5.00 deg. The translation at that step is 2.21 mm, under the 5 mm position limit. The gripper effort is at the existing 2.5 N·m limit. The measured joint is 1.071 rad, so unused travel remains, but the fixed pad is on `gripper_link` and does not move with the jaw. More closing cannot close a 21 mm fixed gap. The cause is the offset between the two inward surfaces.

On the closest step the callback reports `pad_piece_moving_288` at separation `−0.57` mm with impulse 0.0057 N·s, and `pad_piece_moving_196` at `+0.30` mm with impulse 0. There is no fixed-pad header. Load-bearing contact requires the intended pad pair, separation within 1 mm, and impulse above the noise floor. The floor recorded for this run is 0.283 N·s, and it includes contacts from the rejected centering hold, so it is not a clean no-contact baseline. The moving-pad impulse is below that recorded floor either way, and one pad is not a bilateral grasp. The consecutive loaded count is 0. The required run is 6 steps.

`closure_gaps.png` shows the two gaps and the gripper effort. The moving-gap trace breaks where the selector has no inward piece for a step. Those missing samples are not filled in.

The lift requires six consecutive steps with both pads loaded and no non-pad contact. That did not happen. The lift status is `blocked`, reason `bilateral_contact_absent`. No waypoint was executed.

## Tests

Focused checks live in `tests/test_grasp_alignment.py`: 22 passed in 0.14 s. They cover the closing-axis inward surface and its identity, the three contact classes, rejection when a non-pad body arrives first, the 240-step settle and the 0.02 rad gate, a command taken from the measured joint, the six-step loaded bilateral rule, a blocked lift when that contact is absent, and convex-hull overfill. The full suite is 451 passed and 2 failed in 226.72 s. Both failures are the existing Stokes EXR tests in `tests/test_phase4.py`. No render was written for them. SHA-256 hashes of the code and the artifacts are in `final_report.json`.
