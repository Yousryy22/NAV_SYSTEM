"""
sensors.py: ros 2 Sensor Subscriber Node
Subscribes to all robot sensors and writes into a SharedData instance that
is protected by a threading.Lock so the Tkinter GUI thread can read safely 
without blocking.

Usage (from main.py):
    shared = SharedData()
    t = threading.Thread(target=run_sensor_node, args=(shared,), daemon=True)
    t.start()

it subscribes to all robot sensors.
Stores sensor data in one shared object (SharedData).
Uses a lock so ROS and Tkinter can safely access the same data.
Runs as a background thread
"""

import threading
import math
import time
import numpy as np
import cv2

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan, Imu, NavSatFix
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import TwistStamped, Twist, Polygon



#  quaternion to euler for imu conversion
def euler_from_quaternion(x: float, y: float, z: float, w: float):
    """
        we only need yaww
    """
    # # roll  (rotation around x-axis)
    # sinr_cosp = 2.0 * (w * x + y * z)
    # cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    # roll = math.atan2(sinr_cosp, cosr_cosp)

    # # pitch (rotation around y-axis)
    # sinp = 2.0 * (w * y - z * x)
    # if abs(sinp) >= 1.0:
    #     pitch = math.copysign(math.pi / 2.0, sinp)   # clamp at ±90°
    # else:
    #     pitch = math.asin(sinp)

    # yaw   (rotation around z-axis)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return yaw

def gps_to_metres(lat, lon, lat0, lon0):
    """Equirectangular projection → (east_m, north_m) offset from (lat0, lon0)."""
    east  = (lon - lon0) * math.cos(math.radians(lat0)) * 111_320.0
    north = (lat - lat0) * 110_540.0
    return east, north


#  SharedData: single source of truth between ROS thread & GUI thread

class SharedData:
    """
    Thread-safe container for all live sensor data.
    The ROS node writes through self._lock.
    The GUI calls  snapshot()  to get a safe point-in-time copy.
    """

    _MAX_HISTORY: int = 600   # max stored positions in path/GPS trails

    def __init__(self):
        self._lock = threading.Lock()

        # lidar
        self.lidar_points: list     = []            # [(x, y), …] rover frame, m
        self.lidar_min_dist: float  = float('inf')  # nearest valid return, m
        self.lidar_num_points: int  = 0
        self.lidar_active: bool     = False
        self.lidar_stamp: float     = 0.0

        # imu
        self.imu_roll:  float = 0.0     # rad
        self.imu_pitch: float = 0.0
        self.imu_yaw:   float = 0.0
        self.imu_ang_vel_x: float = 0.0    # rad/s
        self.imu_ang_vel_y: float = 0.0
        self.imu_ang_vel_z: float = 0.0
        self.imu_lin_acc_x: float = 0.0    # m/s²
        self.imu_lin_acc_y: float = 0.0
        self.imu_lin_acc_z: float = 0.0
        self.imu_active: bool  = False
        self.imu_stamp: float  = 0.0

        # gps
        self.gps_lat:    float = 0.0    # degrees
        self.gps_lon:    float = 0.0
        self.gps_alt:    float = 0.0    # metres MSL
        self.gps_status: int   = -1     # NavSatStatus: -1 no fix, 0 fix, 1 SBAS, 2 GBAS
        self.gps_active: bool  = False
        self.gps_stamp:  float = 0.0

        # motion commands (from local_planner.py → SensorHub → /cmd_vel)
        self.cmd_v: float = 0.0  # Linear velocity (forward/back)
        self.cmd_w: float = 0.0  # Angular velocity (turning)

        # local planner
        self.local_target_x: float = None  # m (odom frame)
        self.local_target_y: float = None  # m (odom frame)
        self.local_target_theta: float = 0.0   # radians
        self.local_path: list = []         # [(wx, wy), ...] in odom frame
        self.planner_status: str = "Idle"

        # First valid GPS fix : used as global-map origin
        self.gps_origin_lat = None   #float or None
        self.gps_origin_lon = None

        # GPS position trail  [(lat, lon),… ]
        self.gps_history: list = []

        # ── Wheel Encoders  (raw wheel odometry – /odom/unfiltered) ─────────────
        # The encoder topic publishes nav_msgs/Odometry (NOT JointState).
        # twist.linear.x / angular.z are used directly.
        # Individual wheel speeds are derived via differential-drive kinematics:
        #   v_left  = v − ω × (wheelbase / 2)
        #   v_right = v + ω × (wheelbase / 2)
        # enc_theta is the heading from pure encoder dead-reckoning (no fusion).
        # Compare it to odom_theta (EKF fused) to see the EKF correction.
        self.enc_vx:          float = 0.0   # m/s   forward speed from encoder odom
        self.enc_vtheta:      float = 0.0   # rad/s angular speed from encoder odom
        self.enc_theta:       float = 0.0   # rad   dead-reckoning yaw (from quaternion)
        self.enc_left_speed:  float = 0.0   # m/s   derived left-wheel linear speed
        self.enc_right_speed: float = 0.0   # m/s   derived right-wheel linear speed
        self.enc_x:           float = 0.0   # m     accumulated encoder position x
        self.enc_y:           float = 0.0   # m     accumulated encoder position y
        self.enc_active: bool  = False
        self.enc_stamp:  float = 0.0

        # fused odom
        self.odom_x:      float = 0.0   # m  (odom frame)
        self.odom_y:      float = 0.0
        self.odom_theta:  float = 0.0   # rad  (yaw)
        self.odom_vx:     float = 0.0   # m/s  (body-frame forward)
        self.odom_vy:     float = 0.0
        self.odom_vtheta: float = 0.0   # rad/s
        self.odom_active: bool  = False
        self.odom_stamp:  float = 0.0

        # Odometry position trail  [(x, y), …]
        self.odom_history: list = []

        # line detection pose
        self.line_heading: float = 0.0
        self.line_active: bool = False
 
        # Warp parameters — used by Option A (_cb_line_point) to convert raw
        # pixel-space Polygon points into a metric heading.
        # Must match the values used in BirdseyePathNode.
        # Adjust these to your actual camera calibration.
        self.lane_img_w:   float = 1280.0   # warped image width  (px)
        self.lane_img_h:   float = 480.0    # warped image height (px)
        self.lane_real_w:  float = 1.5      # real-world width    (m)
        self.lane_real_d:  float = 2.5      # real-world depth    (m)
        # Perspective warp matrix M — set at runtime by SensorHub.__init__
        # using the same src_points as BirdseyePathNode.
        self.lane_warp_M = None             # np.ndarray (3×3) or None
 

        # fused global odom
        self.global_odom_x:      float = 0.0   # m  (global frame)
        self.global_odom_y:      float = 0.0
        self.global_odom_theta:  float = 0.0   # rad  (yaw)
        self.global_odom_vx:     float = 0.0   # m/s  (body-frame forward)
        self.global_odom_vy:     float = 0.0
        self.global_odom_vtheta: float = 0.0   # rad/s
        self.global_odom_active: bool  = False
        self.global_odom_stamp:  float = 0.0

        # global Odometry position trail  [(x, y), …]
        self.global_odom_history: list = []

        # global waypoints (### set in main.py)
        # self.global_goals: list = []

        # self.mission_state: str = "LANE1"
        # self.mission_wp_idx: int = 0   # index into global_goals during WAYPOINTS


    def snapshot(self) -> dict:
        """
        Return a shallow-copy dict of all public attributes (thread-safe).
        List fields are deep-copied so the GUI can iterate without racing.
        """
        with self._lock:
            snap = {}
            for k, v in vars(self).items():
                if k.startswith('_'):
                    continue
                snap[k] = list(v) if isinstance(v, list) else v
            return snap


#  SensorHub: ros 2 node

class SensorHub(Node):
    """
    Subscribes to all five sensor topics and pushes data into SharedData.

    Topic names follow the ROS 2 / robot_localization convention but can be
    remapped at launch time.
    """

    # ros topics:
    LIDAR_TOPIC    = '/scan'
    IMU_TOPIC      = '/imu/data'
    GPS_TOPIC      = '/fix'
    ENCODER_TOPIC  = '/odom/unfiltered'   # nav_msgs/Odometry  ← raw encoder odom
    ODOMETRY_TOPIC = '/odometry/global'    # nav_msgs/Odometry  ← EKF fused output
    GLOBAL_ODOMETRY_TOPIC = '/odometry/global'   # nav_msgs/Odometry  ← EKF fused global frame

    #LANE MASK TOPICS
    POSE_TOPIC      = '/line_point'   # Option A: raw pixel Polygon
    LANE_POSE_TOPIC = '/lane_pose'    # Option B: metric Path from BirdseyePathNode

    # Perspective warp source points — MUST match BirdseyePathNode src_points.
    # These are the four corners of the lane region in raw image pixel coords:
    # [top-left, top-right, bottom-left, bottom-right]
    # Adjust to your actual calibration.
    _WARP_SRC = np.array([
        [ 652.8,  48.0],
        [1267.2,  48.0],
        [ 652.8, 480.0],
        [1267.2, 480.0],
    ], dtype= np.float32)

    # Lateral distance between the two drive-wheel contact centrelines (metres).
    # Only used to decompose body-frame twist → individual wheel speeds.
    WHEELBASE_M = 0.40   # ← adjust to your rover's actual wheel track

    Lidar_safe_distance = 0.3

    def __init__(self, shared_data: SharedData):
        super().__init__('sensor_hub')
        self.data = shared_data

        # Pre-compute perspective warp matrix (Option A)
        # Mirrors exactly what BirdseyePathNode does so pixel :metric conversion
        # is consistent between the two approaches.
        img_w = int(self.data.lane_img_w)
        img_h = int(self.data.lane_img_h)
        dst = np.array([
            [0,        0       ],
            [img_w-1,  0       ],
            [0,        img_h-1 ],
            [img_w-1,  img_h-1 ],
        ], dtype=np.float32)
        with self.data._lock:
            self.data.lane_warp_M = cv2.getPerspectiveTransform(self._WARP_SRC, dst)

        self.create_subscription(LaserScan,  self.LIDAR_TOPIC,    self._cb_lidar,    10)
        self.create_subscription(Imu,         self.IMU_TOPIC,      self._cb_imu,      10)
        self.create_subscription(NavSatFix,   self.GPS_TOPIC,      self._cb_gps,      10)
        self.create_subscription(Odometry,    self.ENCODER_TOPIC,  self._cb_encoders, 10)
        self.create_subscription(Odometry,    self.ODOMETRY_TOPIC, self._cb_odom,     10)
        self.create_subscription(Odometry,    self.GLOBAL_ODOMETRY_TOPIC, self._cb_global_odom, 10)
         #OPTION A: /line_point (raw pixel Polygon)
        # Works with BirdseyePathNode running alongside.
        # Applies the same perspective warp internally so heading is metric.
        self.create_subscription(Polygon, self.POSE_TOPIC, self._cb_line_point, 10)
 
        # OPTION B: /lane_pose (metric Path)
        # BirdseyePathNode already does the full warp + conversion.
        # Heading is extracted directly from the first two poses.
        # self.create_subscription(Path, self.LANE_POSE_TOPIC, self._cb_lane_pose, 10)
 
        #########################
        self.get_logger().info(
        'SensorHub ready – subscribed to:\n'
        f'  {self.LIDAR_TOPIC}  |  {self.IMU_TOPIC}  |  {self.GPS_TOPIC}\n'
        f'  {self.ENCODER_TOPIC}  |  {self.ODOMETRY_TOPIC}  |  {self.GLOBAL_ODOMETRY_TOPIC}  |  {self.POSE_TOPIC}'
        )
        # Publisher for motor commands
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        # Timer to continuously publish velocity at 10 Hz
        self.cmd_timer = self.create_timer(0.1, self._publish_cmd_vel)

    # lidar

    def _cb_lidar(self, msg: LaserScan):
        """Convert polar scan to Cartesian (x, y) points in the rover frame."""
        pts: list    = []
        valid_r: list = []

        for i, r in enumerate(msg.ranges):
            if (max(self.Lidar_safe_distance , msg.range_min) < r < msg.range_max) and math.isfinite(r):
                angle = msg.angle_min + i * msg.angle_increment
                pts.append((r * math.cos(angle), r * math.sin(angle)))
                valid_r.append(r)

        with self.data._lock:
            self.data.lidar_points     = pts
            self.data.lidar_min_dist   = min(valid_r) if valid_r else float('inf')
            self.data.lidar_num_points = len(pts)
            self.data.lidar_active     = True
            self.data.lidar_stamp      = time.time()

    # imu

    def _cb_imu(self, msg: Imu):
        roll, pitch, yaw = euler_from_quaternion(
            msg.orientation.x, msg.orientation.y,
            msg.orientation.z, msg.orientation.w)

        with self.data._lock:
            self.data.imu_roll      = roll
            self.data.imu_pitch     = pitch
            self.data.imu_yaw       = yaw
            self.data.imu_ang_vel_x = msg.angular_velocity.x
            self.data.imu_ang_vel_y = msg.angular_velocity.y
            self.data.imu_ang_vel_z = msg.angular_velocity.z
            self.data.imu_lin_acc_x = msg.linear_acceleration.x
            self.data.imu_lin_acc_y = msg.linear_acceleration.y
            self.data.imu_lin_acc_z = msg.linear_acceleration.z
            self.data.imu_active    = True
            self.data.imu_stamp     = time.time()

    # gps

    def _cb_gps(self, msg: NavSatFix):
        """
        NavSatStatus values:
            STATUS_NO_FIX = -1
            STATUS_FIX    =  0   ← valid GPS
            STATUS_SBAS_FIX = 1
            STATUS_GBAS_FIX = 2
        """
        has_fix = msg.status.status >= 0   # STATUS_FIX or better

        with self.data._lock:
            self.data.gps_lat    = msg.latitude
            self.data.gps_lon    = msg.longitude
            self.data.gps_alt    = msg.altitude
            self.data.gps_status = msg.status.status
            self.data.gps_active = True
            self.data.gps_stamp  = time.time()

            if has_fix:
                # Lock the first valid fix as the global-map origin
                if self.data.gps_origin_lat is None:
                    self.data.gps_origin_lat = msg.latitude
                    self.data.gps_origin_lon = msg.longitude
                    self.get_logger().info(
                        f'GPS origin set: {msg.latitude:.7f}, {msg.longitude:.7f}')

                self.data.gps_history.append((msg.latitude, msg.longitude))
                if len(self.data.gps_history) > SharedData._MAX_HISTORY:
                    self.data.gps_history.pop(0)

    # encoders (raw wheel odom)

    def _cb_encoders(self, msg: Odometry):
        """
          pose.pose.orientation   → dead reckoning quaternion : enc_theta (yaw)
          pose.pose.position.x/y  → accumulated encoder position
          twist.twist.linear.x    → body frame forward speed (m/s)
          twist.twist.angular.z   → body frame angular speed (rad/s)

         wheel speeds derived from differential-drive kinematics:
          v_left  = v − ω × (wheelbase / 2)   [m/s]
          v_right = v + ω × (wheelbase / 2)   [m/s]
        """
        v     = msg.twist.twist.linear.x    # m/s
        omega = msg.twist.twist.angular.z   # rad/s  (+ve = CCW / left turn)

        half_b = self.WHEELBASE_M / 2.0
        left_spd  = v - omega * half_b
        right_spd = v + omega * half_b

        # Dead-reckoning yaw directly from the encoder-odom quaternion.
        # Compare this to odom_theta (EKF fused) to see how much the EKF corrects.
        q = msg.pose.pose.orientation
        _, _, enc_yaw = euler_from_quaternion(q.x, q.y, q.z, q.w)

        with self.data._lock:
            self.data.enc_vx          = v
            self.data.enc_vtheta      = omega
            self.data.enc_theta       = enc_yaw
            self.data.enc_left_speed  = left_spd
            self.data.enc_right_speed = right_spd
            self.data.enc_x           = msg.pose.pose.position.x
            self.data.enc_y           = msg.pose.pose.position.y
            self.data.enc_active      = True
            self.data.enc_stamp       = time.time()

    #Fused Odometry(EKF)
    def _cb_odom(self, msg: Odometry):
        q = msg.pose.pose.orientation
        _, _, yaw = euler_from_quaternion(q.x, q.y, q.z, q.w)
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        with self.data._lock:
            self.data.odom_x      = x
            self.data.odom_y      = y
            self.data.odom_theta  = yaw
            self.data.odom_vx     = msg.twist.twist.linear.x
            self.data.odom_vy     = msg.twist.twist.linear.y
            self.data.odom_vtheta = msg.twist.twist.angular.z
            self.data.odom_active = True
            self.data.odom_stamp  = time.time()

            self.data.odom_history.append((x, y))
            if len(self.data.odom_history) > SharedData._MAX_HISTORY:
                self.data.odom_history.pop(0)

    def _publish_cmd_vel(self):
     """Read the latest desired velocity from SharedData and send to ROS."""
     msg = Twist()
     with self.data._lock:
         msg.linear.x = self.data.cmd_v
         msg.angular.z = self.data.cmd_w
     self.cmd_pub.publish(msg)

    def _cb_global_odom(self, msg: Odometry):
        q = msg.pose.pose.orientation
        _, _, yaw = euler_from_quaternion(q.x, q.y, q.z, q.w)
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        with self.data._lock:
            self.data.global_odom_x      = x
            self.data.global_odom_y      = y
            self.data.global_odom_theta  = yaw
            self.data.global_odom_vx     = msg.twist.twist.linear.x
            self.data.global_odom_vy     = msg.twist.twist.linear.y
            self.data.global_odom_vtheta = msg.twist.twist.angular.z
            self.data.global_odom_active = True
            self.data.global_odom_stamp  = time.time()

            self.data.global_odom_history.append((x, y))
            if len(self.data.global_odom_history) > SharedData._MAX_HISTORY:
                self.data.global_odom_history.pop(0)

    ######################## LANE DETECTION CALLBACKS
 
    # ── OPTION A: /line_point (raw pixel Polygon) ─────────────────────────────
    #
    # BirdseyePathNode publishes two raw image-pixel points as a Polygon.
    # We cannot just do atan2(dy, dx) on pixel coords because pixel-space is
    # NOT metric (the perspective warp is non-linear).
    #
    # Fix: apply the same perspective warp matrix M that BirdseyePathNode uses,
    # then compute atan2 in the warped space using the metres-per-pixel scale.
    #
    #   heading = atan2(Δy_warped * mpp_y,  Δx_warped * mpp_x)
    #
    # This gives a true metric angle in the robot (base_link) frame.
 
    def _cb_line_point(self, msg: Polygon):
        """
        Option A — /line_point (geometry_msgs/Polygon).
        Points are raw image pixels.  Apply perspective warp + metric scale
        before computing the heading.
        """
        if len(msg.points) < 2:
            return
 
        with self.data._lock:
            M     = self.data.lane_warp_M
            img_w = self.data.lane_img_w
            img_h = self.data.lane_img_h
            mpp_x = self.data.lane_real_w / img_w   # metres per pixel, x
            mpp_y = self.data.lane_real_d / img_h   # metres per pixel, y
 
        if M is None:
            return  # warp matrix not ready yet
 
        # Warp both raw pixel points into the bird's-eye (rectified) image
        p0_raw = np.array([[[msg.points[0].x, msg.points[0].y]]], dtype=np.float32)
        p1_raw = np.array([[[msg.points[1].x, msg.points[1].y]]], dtype=np.float32)
 
        p0_w = cv2.perspectiveTransform(p0_raw, M)[0, 0]   # [bx0, by0]
        p1_w = cv2.perspectiveTransform(p1_raw, M)[0, 0]   # [bx1, by1]
 
        # Δ in warped pixels, then scaled to metres
        dx_m = (p1_w[0] - p0_w[0]) * mpp_x
        dy_m = (p1_w[1] - p0_w[1]) * mpp_y
 
        # BirdseyePathNode uses  atan2(-dy * mpp_y, dx * mpp_x)
        # The minus sign on dy converts image-y (down) to robot-y (forward).
        heading = math.atan2(-dy_m, dx_m)
 
        with self.data._lock:
            self.data.line_heading = heading
            self.data.line_active  = True
 
    # ── OPTION B: /lane_pose (metric nav_msgs/Path) ───────────────────────────
    # BirdseyePathNode already does the full warp + metric conversion and
    # publishes a Path in base_link frame.  We just read the first two poses
    # and compute atan2 — no pixel math needed here at all.
    #
    # To switch to this approach:
    #   1. Comment out the Option A subscription in __init__
    #   2. Uncomment the Option B subscription in __init__
    #   3. Nothing else changes — line_heading and line_active are set the same way.
 
    def _cb_lane_pose(self, msg: Path):
        """
        Option B — /lane_pose (nav_msgs/Path).
        Points are already in metric robot frame.  Extract heading from the
        direction between the first two poses.
        """
        if len(msg.poses) < 2:
            return
 
        x0 = msg.poses[0].pose.position.x
        y0 = msg.poses[0].pose.position.y
        x1 = msg.poses[1].pose.position.x
        y1 = msg.poses[1].pose.position.y
 
        dx = x1 - x0
        dy = y1 - y0
 
        if abs(dx) < 1e-9 and abs(dy) < 1e-9:
            return  # degenerate path, skip
 
        heading = math.atan2(dy, dx)
 
        with self.data._lock:
            self.data.line_heading = heading
            self.data.line_active  = True


# called by main.py 


def run_sensor_node(shared_data: SharedData) -> None:
    """
    Initialise ROS 2, spin SensorHub, and clean up on exit.
    Designed to run in a daemon background thread started by main.py.

    Example:
        t = threading.Thread(target=run_sensor_node, args=(shared,), daemon=True)
        t.start()
    """
    try:
        rclpy.init()
        node = SensorHub(shared_data)
        rclpy.spin(node)
        node.destroy_node()
    except Exception as exc:
        print(f'[SensorHub] ROS error: {exc}')
    finally:
        try:
            rclpy.shutdown()
        except RuntimeError:
            pass   # already shut down