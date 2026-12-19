"""sensor_sim: closed-loop robot policy learning with physically rendered versus approximate sensors.

A physics backend (Isaac Sim) steps the robot and the task object; a sensor
backend (Mitsuba 3 plus VisionSIM emulators) renders polarization, stereo,
iToF, event and IMU measurements from each snapshot, both physically and with
cheap approximations; a policy (ACT) learns from scripted demonstrations and is
evaluated closed loop. Every part is chosen by name in an experiment config.
"""

__version__ = "0.1.0"
