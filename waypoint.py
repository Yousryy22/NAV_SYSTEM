"""
- contains local and global planner

LiDAR + Current Robot Position + Goal
                 
1      build occupancy grid
                 
2      inflate Obstacles for safety
                 
3      A* Search path generation
                 
4      Save Path for Controller
"""




import time
import threading
import math
import numpy as np
from scipy import ndimage
from pathfinding.core.diagonal_movement import DiagonalMovement
from pathfinding.core.grid import Grid
from pathfinding.finder.a_star import AStarFinder


def gps_to_metres(lat, lon, lat0, lon0):
    """Equirectangular projection → (east_m, north_m) offset from (lat0, lon0).
    Must match the projection used in main.py / sensors.py so that GPS
    waypoints and the rover's global-frame position share one flat frame."""
    east  = (lon - lon0) * math.cos(math.radians(lat0)) * 111_320.0
    north = (lat - lat0) * 110_540.0
    return east, north


class LocalPlannerNode:
    def __init__(self, shared_data):
        self.data = shared_data
        
        # Grid settings
        self.GRID_RESOLUTION = 0.1
        self.GRID_WIDTH_M = 12.0
        self.MAX_CELLS = int(self.GRID_WIDTH_M / self.GRID_RESOLUTION)
        self.ROBOT_SIZE = 0.3
        self.SAFETY_MARGIN_M = 0.5
        self.HZ = 3.0  # Run planner at 3 Hz

        # global waypoint follower (shared_data.global_goals)
        self.WP_TOLERANCE_M = 1.0   # distance at which a waypoint counts as "reached"
        self.wp_idx = 0              # index into shared_data.global_goals
        self._waiting_msg_shown = False

    def _world_to_grid(self, wx, wy, rover_x, rover_y):
        """Map a world coordinate to the local sliding grid centered on the rover."""
        # Shift coordinate so rover is at grid center
        rel_x = wx - rover_x + (self.GRID_WIDTH_M / 2.0)
        rel_y = wy - rover_y + (self.GRID_WIDTH_M / 2.0)
        
        idx_x = int(rel_x / self.GRID_RESOLUTION)
        idx_y = int(rel_y / self.GRID_RESOLUTION)
        return idx_x, idx_y

    def _grid_to_world(self, idx_x, idx_y, rover_x, rover_y):
        """Map a grid index back to world (odom) coordinates."""
        wx = (idx_x * self.GRID_RESOLUTION) - (self.GRID_WIDTH_M / 2.0) + rover_x
        wy = (idx_y * self.GRID_RESOLUTION) - (self.GRID_WIDTH_M / 2.0) + rover_y
        return wx, wy

    def _next_waypoint_target(self, snap):
        """
        Drive shared_data.global_goals in order.

        The GPS waypoints live in the global frame (metres from the first
        initial GPS fix, same projection as gps_to_metres in main.py).
        The local A* grid / obstacle avoidance in this file works in the local
        odom frame (snap['odom_x'/'odom_y'/'odom_theta']), which can
        differ from the global frame by an (unknown, possibly drifting)
        rotation+offset. We have both poses live (odom_* and global_odom_*),
        so we transform the waypoint's position *relative to the robot* from
        the global frame into the local frame and use that as local_target.
        (global is more trusted as it's corrected by the gps with high accuracy(~ 0.7 covariance))
        Returns (target_x, target_y) in the local/odom frame, or None if
        there is currently no waypoint to drive to (mission complete or the
        required data isn't available yet).
        """
        goals = snap['global_goals']
        if not goals:
            self.wp_idx = 0
            return None

        if snap['gps_origin_lat'] is None or not snap['global_odom_active']:
            if not self._waiting_msg_shown:
                print('[Waypoint] Waiting for GPS fix / global odometry before navigating…')
                self._waiting_msg_shown = True
            return None
        self._waiting_msg_shown = False

        if self.wp_idx >= len(goals):
            return None  # all waypoints already reached

        wlat, wlon = goals[self.wp_idx]
        wp_gx, wp_gy = gps_to_metres(wlat, wlon,
                                      snap['gps_origin_lat'], snap['gps_origin_lon'])

        # Ground-truth distance to the waypoint, measured in the global frame.
        dist = math.hypot(wp_gx - snap['global_odom_x'], wp_gy - snap['global_odom_y'])

        if dist < self.WP_TOLERANCE_M:
            print(f"[Waypoint] Reached WP{self.wp_idx + 1} "
                  f"(lat={wlat:.7f}, lon={wlon:.7f}, dist={dist:.2f} m)")
            self.wp_idx += 1
            if self.wp_idx >= len(goals):
                print('[Waypoint] All waypoints reached.')
                return None
            wlat, wlon = goals[self.wp_idx]
            wp_gx, wp_gy = gps_to_metres(wlat, wlon,
                                          snap['gps_origin_lat'], snap['gps_origin_lon'])

        # Rotation between the global frame and the local odom frame,
        # inferred from the robot's current heading in each.
        dtheta = snap['global_odom_theta'] - snap['odom_theta']
        cos_d, sin_d = math.cos(-dtheta), math.sin(-dtheta)

        # Vector from robot to waypoint, expressed in the global frame...
        rel_gx = wp_gx - snap['global_odom_x']
        rel_gy = wp_gy - snap['global_odom_y']

        # ...rotated into the local (odom) frame...
        rel_lx = rel_gx * cos_d - rel_gy * sin_d
        rel_ly = rel_gx * sin_d + rel_gy * cos_d

        # ...and added to the robot's current local pose to get the target.
        target_x = snap['odom_x'] + rel_lx
        target_y = snap['odom_y'] + rel_ly
        return target_x, target_y

    def run(self):
        """Main planner loop running in a background thread."""
        while True:
            time.sleep(1.0 / self.HZ)
            
            snap = self.data.snapshot()

            if not snap['odom_active']:
                continue

            # Waypoint mode: if any GPS goals are queued, they drive the
            # local target automatically. Otherwise fall back to whatever
            # local_target was set manually (e.g. by dragging on the map).
            wp_target = self._next_waypoint_target(snap)
            if snap['global_goals']:
                if wp_target is None:
                    # No current waypoint (waiting for GPS, or mission done)
                    with self.data._lock:
                        self.data.local_target_x = None
                        self.data.local_target_y = None
                        self.data.local_path = []
                        self.data.cmd_v = 0.0
                        self.data.cmd_w = 0.0
                    continue
                target_x, target_y = wp_target
                with self.data._lock:
                    self.data.local_target_x = target_x
                    self.data.local_target_y = target_y
            else:
                if snap['local_target_x'] is None:
                    continue
                target_x = snap['local_target_x']
                target_y = snap['local_target_y']

            rx = snap['odom_x']
            ry = snap['odom_y']
            rth = snap['odom_theta']

            # 1. Build Occupancy Grid
            grid_mat = np.ones((self.MAX_CELLS, self.MAX_CELLS), dtype=np.int8)
            
            # Transform LiDAR from rover frame to world (odom) frame, then to grid
            cos_t, sin_t = math.cos(rth), math.sin(rth)
            for (lx, ly) in snap['lidar_points']:
                wx = rx + lx * cos_t - ly * sin_t
                wy = ry + lx * sin_t + ly * cos_t
                
                gx, gy = self._world_to_grid(wx, wy, rx, ry)
                if 0 <= gx < self.MAX_CELLS and 0 <= gy < self.MAX_CELLS:
                    grid_mat[gy, gx] = 0 # Mark obstacle

            # Inflate obstacles
            inflation_cells = max(1, int((self.ROBOT_SIZE / 2 + self.SAFETY_MARGIN_M) / self.GRID_RESOLUTION))
            structure = ndimage.generate_binary_structure(2, 2)
            inflated = ndimage.binary_dilation(1 - grid_mat, structure=structure, iterations=inflation_cells)
            grid_mat = 1 - inflated.astype(np.int8)

            # 2. Pathfinding setup
            pf_grid = Grid(matrix=grid_mat.tolist())
            
            start_gx, start_gy = self._world_to_grid(rx, ry, rx, ry)
            target_gx, target_gy = self._world_to_grid(target_x, target_y, rx, ry)

            # Clamp target to grid edges if it's currently outside the 10x10m local window
            target_gx = max(0, min(self.MAX_CELLS - 1, target_gx))
            target_gy = max(0, min(self.MAX_CELLS - 1, target_gy))

            start_node = pf_grid.node(start_gx, start_gy)
            end_node = pf_grid.node(target_gx, target_gy)
            finder = AStarFinder(diagonal_movement=DiagonalMovement.always)

            # 3. Find Path
            path, _ = finder.find_path(start_node, end_node, pf_grid)

            # 4. Convert back to world coordinates
            world_path = []
            if len(path) > 0:
                for p in path:
                    wx, wy = self._grid_to_world(p.x, p.y, rx, ry)
                    world_path.append((wx, wy))
            
            # 5. Path Following Controller (Drive the Robot)
            cmd_v = 0.0
            cmd_w = 0.0
            
            if len(world_path) > 1:
                # Pick a point slightly ahead on the path to steer towards (Lookahead)
                lookahead_idx = min(2, len(world_path) - 1)
                lookahead_x, lookahead_y = world_path[lookahead_idx]
                
                # Calculate angle to the target point
                dx = lookahead_x- rx
                dy = lookahead_y - ry
                target_heading = math.atan2(dy, dx)
                
                # Calculate heading error (normalize between -pi and pi)
                heading_error = target_heading - rth
                heading_error = (heading_error + math.pi) % (2 * math.pi) - math.pi
                
                distance_to_goal = math.hypot(target_x - rx, target_y - ry)

                # If we are very close to the goal, stop.
                if distance_to_goal < 0.2:
                    cmd_v = 0.0
                    cmd_w = 0.0
                    world_path = [] # Clear path, we arrived
                else:
                    # P-Controller: Steer harder if the angle error is high
                    cmd_w = 5.5 * heading_error 
                    
                    # Drive forward, but slow down if we are turning sharply
                    cmd_v = 0.5 * max(0.0, math.cos(heading_error))
                    
                    # Clamp max speeds for safety
                    cmd_v = max(-0.5, min(0.5, cmd_v)) # Max 0.5 m/s
                    cmd_w = max(-8.0, min(8.0, cmd_w)) # Max 1.0 rad/s

            # Write path and commands back to SharedData securely
            with self.data._lock:
                self.data.local_path = world_path
                self.data.planner_status = "Driving" if world_path else "Blocked / Arrived"
                self.data.cmd_v = cmd_v
                self.data.cmd_w = cmd_w

def run_planner_node(shared_data):
    planner = LocalPlannerNode(shared_data)
    planner.run()