
a NAV2-like, easy to use Python application for monitoring and locally navigating diffrential-drive robots consisting of: 

- live Tkinter dashboard 
- ROS 2 sensor bridge
- local path planner using A*
- global path planner with GPS waypoint following.


 ![Rover](/res/nav2.jpeg)


```
┌─────────────┐     shared state      ┌───────────────┐
│ sensors.py  │ ───────────────────►  │  SharedData   │
│ (ROS thread)│ ◄───────────────────  │ (thread-safe) │
└─────────────┘                       └──────┬────────┘
                                             │
┌─────────────┐                              │
│ waypoint.py │ ◄────────────────────────────┤
│(planner thd)│ ───────────────────► cmd_v/cmd_w, local_path
└─────────────┘                              │
                                              ▼
                                       ┌─────────────┐
                                       │  main.py    │
                                       │ (GUI thread)│
                                       └─────────────┘
```

## Modules

### `main.py`
A two-panel Tkinter dashboard, run at 20 Hz:

- **Global map** — GPS frame (metres from the first GPS fix): GPS trail,
  waypoint markers, rover marker.
- **Local map** — odometry frame: odom trail, LiDAR points in world frame,
  rover footprint, planned path.
- **Sensor panel** — live IMU, GPS, odometry, fused/global odometry,
  encoders, LiDAR, and velocity readouts, each with a staleness indicator.

Each map supports independent scroll-to-zoom, click-drag pan, and
double-click to re-enable "Follow" (auto-centre on the rover). Right-click
(drag) on the local map sets a manual nav goal by dragging out a
position + heading arrow.

Run with:
```bash
python3 main.py
```

### `sensors.py` — ROS 2 sensor bridge
A ROS 2 node (`SensorHub`) that subscribes to the rover's sensor topics and
writes every reading into a shared, lock-protected `SharedData` object so
the GUI and planner threads can read it safely:

| Topic               | Message type              | Data              |
|---------------------|----------------------------|-------------------|
| `/scan`              | `sensor_msgs/LaserScan`    | LiDAR             |
| `/imu/data`          | `sensor_msgs/Imu`          | IMU               |
| `/fix`                | `sensor_msgs/NavSatFix`    | GPS               |
| `/odom/unfiltered`    | `nav_msgs/Odometry`        | Raw wheel-encoder (diff-drive) odometry |
| `/odometry/local`     | `nav_msgs/Odometry`        | Fused odometry (EKF output) |

It also publishes velocity commands (`cmd_v` / `cmd_w` from the planner) to
`/cmd_vel` at 10 Hz. `run_sensor_node(shared_data)` spins the node; intended
to run in a background thread started from `main.py`.

### `waypoint.py` — local planner
A background-thread planner (`LocalPlannerNode`, run at 3 Hz) that:

1. Builds a local occupancy grid from LiDAR points at a range of 12m, centred on the rover.
2. Inflates obstacles by the robot's radius plus a safety margin.
3. Runs A* (via the `pathfinding` library) from the rover's grid cell to
   the current target's grid cell.
4. Converts the resulting path back to world coordinates.
5. Drives a simple proportional heading/velocity controller along the path,
   writing `cmd_v` / `cmd_w` back to `SharedData`.

**Waypoint following:** if `shared_data.global_goals` (a list of
`(lat, lon)` tuples) is non-empty, the planner walks through them in order,
transforming each GPS waypoint into the rover's local odometry frame (which
can drift/rotate relative to the GPS frame) using the live global and local
poses. A waypoint counts as reached once the rover is within
`WP_TOLERANCE_M` (1.0 m) of it. If `global_goals` is empty, the planner
instead drives toward whatever `local_target_x/y` was last set manually
(e.g. by dragging a goal on the GUI's local map).

## Data flow

All three modules communicate exclusively through the shared `SharedData`
instance (defined in `sensors.py`), guarded by `SharedData._lock`:

- `sensors.py` **writes** live sensor readings and pose estimates.
- `waypoint.py` **reads** the current snapshot, **writes** `local_path`,
  `cmd_v`, `cmd_w`, `planner_status`, and (in waypoint mode) `local_target_*`.
- `main.py` **reads** everything to render the dashboard, and **writes**
  `local_target_x/y/theta` when the user drags a manual goal on the map.

## Requirements

- Python 3
- ROS 2 (`rclpy`, plus `sensor_msgs`, `nav_msgs`, `geometry_msgs`) — required
  by `sensors.py`
- `numpy`
- `scipy`
- `pathfinding`
- `opencv-python` (`cv2`)
- `tkinter` (usually bundled with Python; on some Linux distros install
  `python3-tk` separately)

Install the non-ROS dependencies with:

```bash
pip install -r requirements.txt
```

## Running

1. Make sure the rover's ROS 2 stack is publishing the topics listed above.
2. Launch the dashboard:
-
   ```bash
   python3 main.py
   ```
   This starts the ROS sensor thread and the local planner thread, then
   opens the GUI.
3. To drive to specific coordinates, either:
   - Add `(lat, lon)` tuples to `shared.global_goals` (see the `__main__`
     block in `main.py` for an example), or
   - Right-click-drag a goal directly on the local map in the GUI.



 ![Rover](/res/nav1.jpeg)
<h3 align="center">Testing navigation with gazebo</h3>