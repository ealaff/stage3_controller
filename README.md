# Official run

Package: `stage3_hybrid`  
Entry point (no arguments):

```bash
ros2 run stage3_hybrid controller
```

Measured time to first movement: **1.45–1.73 seconds** in local
learned-race validation across the three practice tracks, with valid
LiDAR and odometry.

## Controller

ROS 2 Jazzy controller using LiDAR and odometry only. Practice uses
Disparity Extender and learns a trajectory. Race uses Adaptive Pure Pursuit
with adaptive lookahead and braking, or reactive driving when learned data
is missing or invalid. Wall checks and collision recovery remain active.

Practice/reactive speed ceiling: **6 m/s**. Learned-race ceiling: **12 m/s**.
All driving code and parameters are in `stage3_hybrid/controller.py`.
No maps, predefined waypoints or recorded racing lines are included.

## Build and run

Source ROS 2 Jazzy and the official simulator underlay, then run from a
workspace containing this package:

```bash
colcon build --symlink-install
source install/setup.bash
ros2 run stage3_hybrid controller
```

Dependencies are declared in `package.xml`: rclpy, sensor_msgs, nav_msgs,
std_msgs, ackermann_msgs, NumPy and SciPy.

## Practice and race

The platform supplies `F1TENTH_MODE`, `F1TENTH_DATA_DIR` and
`F1TENTH_TMP_DIR`. Practice saves learned data atomically in the supplied
data directory. Race reads that directory without writing to it.
Unset mode uses race with empty-data reactive fallback.

The controller does not launch the simulator or RViz and requires no input.

## Validation

The optimized configuration completed three collision-free learned-race
laps on each practice track:

| Track | Lap times (s) | Three-lap total (s) | Collisions |
| --- | --- | --- | --- |
| Monza | 58.82, 59.48, 59.46 | 177.76 | 0 |
| Zandvoort | 63.49, 62.81, 62.61 | 188.91 | 0 |
| Hockenheim | 56.95, 57.06, 56.96 | 170.97 | 0 |

The package also passed a fresh-workspace ROS 2 Jazzy build.
These performance runs used the official simulator directly. The full
practice, race and race-empty read-only sandbox checks have not been rerun
with these optimized parameters.
