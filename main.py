"""
main.py: 

- contains the gui and main loop for the robot navigation system.

  ┌──────────────────────┬───────────────────────┐
  │     GLOBAL MAP       │      LOCAL MAP        │
  │  GPS frame (metres   │  Odom frame (metres)  │
  │  from first fix)     │  Rover moves freely   │
  │                      │                       │
  │  • GPS trail         │  • Odom trail         │
  │  • Waypoints         │  • LiDAR in world     │
  │  • Rover marker      │  • Rover footprint    │
  └──────────────────────┴───────────────────────┘
  ┌──────────────────────────────────────────────┐
  │  IMU │ GPS │ ODOM │ ENCODERS │ LiDAR │  VEL  │
  └──────────────────────────────────────────────┘
                        GUI
"""

import tkinter as tk
import threading
import math
import time
from waypoint import run_planner_node
from sensors import SharedData, run_sensor_node


########### initial params

# Rover geometry (metres, rover frame: +x forward, +y left)
ROVER_LEN  = 0.60
ROVER_WID  = 0.40
WHEEL_L    = 0.22
WHEEL_W    = 0.09
WHEEL_LAT  = ROVER_WID / 2 + WHEEL_W / 2

# Both canvases are square with this pixel size
MAP_PX = 540

# Base scale at zoom = 1  (px / m)
# Local map shows ± 11 m from view centre
LOC_BASE_SCALE  = MAP_PX / 22.0        #  24.5 px/m
# Global map shows ± 150 m from view centre
GLOB_BASE_SCALE = MAP_PX / 300.0      # 1.8 px/m

UPDATE_MS = 50       # 20 Hz
STALE_S   = 1.0      # seconds before sensor dot turns yellow

# Colour palette 
C_WIN          = '#0d1117'
C_MAP_BG       = '#0d1117'
C_HEADER_BG    = '#161b22'
C_CARD_BG      = '#13181f'
C_BORDER       = '#21262d'

C_GRID_MINOR   = '#161b22'
C_GRID_MAJOR   = '#1f2730'
C_GRID_ORIGIN  = '#2d3741'
C_GRID_LABEL   = '#30363d'

C_ROVER_BODY   = '#1f6feb'
C_ROVER_EDGE   = '#58a6ff'
C_WHEEL_FILL   = '#388bfd'
C_HEADING      = '#e3b341'

C_LIDAR_PT     = '#ff7b72'

C_GPS_TRAIL    = '#1a4228'
C_ODOM_TRAIL   = '#1a3a5c'
C_GOAL_FILL    = '#d29922'
C_GOAL_OUTLINE = '#f0f6fc'

C_TEXT         = '#c9d1d9'
C_TEXT_DIM     = '#484f58'
C_TEXT_LABEL   = '#8b949e'
C_TEXT_BRIGHT  = '#f0f6fc'

C_IND_GREEN    = '#3fb950'
C_IND_YELLOW   = '#d29922'
C_IND_RED      = '#f85149'

# GPS fix status known from gps topic
_GPS_FIX_TXT = {-1: 'No Fix', 0: 'GPS', 1: 'SBAS', 2: 'GBAS/RTK'}
_GPS_FIX_CLR = {-1: C_IND_RED, 0: C_IND_GREEN, 1: C_IND_GREEN, 2: C_IND_GREEN}


########  VIEW STATE : zoom + pan for one map canvas


class ViewState:
    """
    Encapsulates the viewport for one map canvas.

    World frame convention:  +x → right/east,  +y → up/north  (metres)
    Canvas frame convention: origin top-left,   +y → down      (pixels)
    w2c / c2w handle the y-flip automatically.

    Follow mode (default ON):
      Every frame, apply_follow() moves the view centre to the rover position.
      The rover always appears visible; the world scrolls around it.

    Pan mode (activated by left-drag):
      User moves the view manually. Follow is re-enabled by double-click or
      by pressing the "Follow" button in the map header.
    """

    ZOOM_MIN  = 0.03    # zoom multiplier lower bound
    ZOOM_MAX  = 100.0   # zoom multiplier upper bound
    ZOOM_STEP = 1.15    # factor per mouse-wheel click

    def __init__(self, base_scale: float, canvas_px: int):
        self.base_scale: float = base_scale
        self.canvas_px:  int   = canvas_px
        self.zoom:       float = 1.0
        self.follow:     bool  = True    # auto-pan to rover each frame
        self.cx:         float = 0.0    # world x at canvas centre (m)
        self.cy:         float = 0.0    # world y at canvas centre (m)

        # Drag-to-pan bookkeeping
        self._dw_x = None
        self._dw_y = None

    # core properties

    @property
    def scale(self) -> float:
        """Effective pixels per metre at current zoom."""
        return self.base_scale * self.zoom

    def world_span(self) -> float:
        """Total metres visible across the canvas width (and height)."""
        return self.canvas_px / self.scale

    def visible_rect(self):
        """(x_min, x_max, y_min, y_max) in world coords currently on canvas."""
        hw = self.canvas_px / 2.0 / self.scale
        return self.cx - hw, self.cx + hw, self.cy - hw, self.cy + hw

    # coordinate transforms 

    def w2c(self, wx: float, wy: float):
        """World metres → canvas pixels."""
        half = self.canvas_px / 2.0
        return (half + (wx - self.cx) * self.scale,
                half - (wy - self.cy) * self.scale)

    def c2w(self, px: float, py: float):
        """Canvas pixels → world metres."""
        half = self.canvas_px / 2.0
        return (self.cx + (px - half) / self.scale,
                self.cy - (py - half) / self.scale)

    # zooming

    def wheel_zoom(self, zoom_in: bool, at_px: float, at_py: float):
        """
        Zoom in/out keeping the canvas point (at_px, at_py) pinned to its
        world position.
        In Follow mode the zoom is anchored to canvas centre (= rover),
        so the rover stays centred and the scale changes.
        """
        if self.follow:
            at_px = self.canvas_px / 2.0
            at_py = self.canvas_px / 2.0

        wx, wy = self.c2w(at_px, at_py)

        factor    = self.ZOOM_STEP if zoom_in else 1.0 / self.ZOOM_STEP
        self.zoom = max(self.ZOOM_MIN, min(self.ZOOM_MAX, self.zoom * factor))

        #re-pin: after scale change keep (at_px, at_py) over (wx, wy)
        half      = self.canvas_px / 2.0
        self.cx   = wx - (at_px - half) / self.scale
        self.cy   = wy + (at_py - half) / self.scale

    # panning

    def drag_start(self, px: float, py: float):
        """Record anchor world-point and disable follow."""
        self._dw_x, self._dw_y = self.c2w(px, py)
        self.follow = False

    def drag_move(self, px: float, py: float):
        """Pan so the anchor world-point tracks the cursor."""
        if self._dw_x is None:
            return
        half    = self.canvas_px / 2.0
        self.cx = self._dw_x - (px - half) / self.scale
        self.cy = self._dw_y + (py - half) / self.scale

    def drag_end(self):
        self._dw_x = self._dw_y = None

    # follow mode

    def apply_follow(self, rover_wx: float, rover_wy: float):
        """Move view centre to rover position when follow mode is active."""
        if self.follow:
            self.cx = rover_wx
            self.cy = rover_wy

    def reset_follow(self):
        """Re-enable follow mode (called by double-click or Follow button)."""
        self.follow = True


# helper functions

def gps_to_metres(lat, lon, lat0, lon0):
    """Equirectangular projection → (east_m, north_m) offset from (lat0, lon0)."""
    east  = (lon - lon0) * math.cos(math.radians(lat0)) * 111_320.0
    north = (lat - lat0) * 110_540.0
    return east, north


def indicator_colour(active: bool, stamp: float) -> str:
    if not active:
        return C_IND_RED
    return C_IND_GREEN if (time.time() - stamp) < STALE_S else C_IND_YELLOW


def nice_grid_step(world_span_m: float, target_lines: int = 10) -> float:
    """
    Return a '1/2/5 × 10ⁿ' grid spacing (metres) that gives ≈ target_lines
    across world_span_m.  Always > 0.
    """
    raw = max(world_span_m, 1e-9) / max(target_lines, 1)
    exp = math.floor(math.log10(raw))
    m   = raw / (10 ** exp)
    nice = 1.0 if m < 1.5 else (2.0 if m < 3.5 else (5.0 if m < 7.5 else 10.0))
    return nice * (10 ** exp)


def _fmt_metres(m: float) -> str:
    """Compact human-readable metres string."""
    if abs(m) >= 1000:
        return f'{m/1000:.1f} km'
    if abs(m) >= 1:
        return f'{m:.0f} m'
    return f'{m*100:.0f} cm'


####### main GUI class 

class RobotNavigationGUI:

    def __init__(self, root: tk.Tk, shared_data: SharedData):
        self.root = root
        self.data = shared_data

        # ViewState objects must exist before _build_layout binds events to them
        self._lv = ViewState(LOC_BASE_SCALE,  MAP_PX)
        self._gv = ViewState(GLOB_BASE_SCALE, MAP_PX)

        # Target dragging state (for click-and-drag goals)
        self._goal_drag_start = None   # (pixel_x, pixel_y)
        self._goal_drag_curr = None    # (pixel_x, pixel_y)

        self.root.title('Robot Navigation System')
        self.root.configure(bg=C_WIN)
        self.root.resizable(False, False)

        self._build_layout()
        self.root.after(200, self._update)

    # layout

    def _build_layout(self):
        # Title bar
        tbar = tk.Frame(self.root, bg=C_HEADER_BG, pady=5)
        tbar.pack(fill='x')
        tk.Label(tbar, text='⬡  ROBOT NAVIGATION SYSTEM',
                 font=('Courier New', 13, 'bold'),
                 bg=C_HEADER_BG, fg='#58a6ff').pack(side='left', padx=12)
        self._clock_var = tk.StringVar(value='')
        tk.Label(tbar, textvariable=self._clock_var,
                 font=('Courier New', 10), bg=C_HEADER_BG,
                 fg=C_TEXT_DIM).pack(side='right', padx=12)
        tk.Frame(self.root, bg=C_BORDER, height=1).pack(fill='x')

        # Maps row
        maps_row = tk.Frame(self.root, bg=C_WIN)
        maps_row.pack(padx=8, pady=(6, 0))

        self.global_canvas, self._gv_span_var, self._gv_follow_btn = \
            self._make_map_panel(maps_row,
                                 'GLOBAL MAP  ·  GPS Coordinates', self._gv)

        tk.Frame(maps_row, bg=C_BORDER, width=2).pack(side='left', fill='y', padx=6)

        self.local_canvas, self._lv_span_var, self._lv_follow_btn = \
            self._make_map_panel(maps_row,
                                 'LOCAL MAP  ·  Odometry Frame  (m)', self._lv)

        self._build_sensor_panel()

    def _goal_press(self, event, view):
        """Start dragging a new Nav Goal."""
        self._goal_drag_start = (event.x, event.y)
        self._goal_drag_curr = (event.x, event.y)

    def _goal_drag(self, event, view):
        """Update the visual arrow while the user holds the right mouse button."""
        if self._goal_drag_start:
            self._goal_drag_curr = (event.x, event.y)

    def _goal_release(self, event, view):
        """Calculate final (X, Y, Theta) and send to the planner."""
        if not self._goal_drag_start:
            return

        # Calculate World Coordinates for Start (Origin) and End (Heading)
        start_px, start_py = self._goal_drag_start
        end_px, end_py = event.x, event.y

        wx_start, wy_start = view.c2w(start_px, start_py)
        wx_end, wy_end = view.c2w(end_px, end_py)

        # Calculate Angle (Theta)
        dx = wx_end - wx_start
        dy = wy_end - wy_start
        
        # If the user just clicked without dragging, default to 0 radians (facing right)
        if math.hypot(dx, dy) < 0.1:
            theta = 0.0
        else:
            theta = math.atan2(dy, dx)

        # Save to SharedData
        with self.data._lock:
            self.data.local_target_x = wx_start
            self.data.local_target_y = wy_start
            self.data.local_target_theta = theta
            self.data.local_path = []  # Clear old path to force re-plan

        # Reset drag state
        self._goal_drag_start = None
        self._goal_drag_curr = None

    def _make_map_panel(self, parent, title: str, view: ViewState):
        """
        Create a titled frame around a Canvas. Bind zoom/pan events.
        Returns (canvas, span_label_var, follow_button).
        """
        outer = tk.Frame(parent, bg=C_BORDER, padx=1, pady=1)
        outer.pack(side='left')
        inner = tk.Frame(outer, bg=C_HEADER_BG)
        inner.pack()

        # Header
        hdr = tk.Frame(inner, bg=C_HEADER_BG, pady=3)
        hdr.pack(fill='x')
        tk.Label(hdr, text=title, font=('Courier New', 9, 'bold'),
                 bg=C_HEADER_BG, fg='#58a6ff').pack(side='left', padx=8)

        # Span readout (updates every frame)
        span_var = tk.StringVar(value='')
        tk.Label(hdr, textvariable=span_var, font=('Courier New', 8),
                 bg=C_HEADER_BG, fg=C_TEXT_DIM).pack(side='right', padx=4)

        # Follow / Free toggle button
        follow_btn = tk.Button(
            hdr, text='⊙ Follow',
            font=('Courier New', 8, 'bold'),
            bg='#1c2128', fg=C_IND_GREEN,
            activebackground='#1c2128', activeforeground=C_IND_GREEN,
            relief='flat', padx=4, pady=0, bd=0, cursor='hand2',
            command=lambda v=view: self._toggle_follow(v),
        )
        follow_btn.pack(side='right', padx=6)

        # Canvas
        canvas = tk.Canvas(inner, width=MAP_PX, height=MAP_PX,
                           bg=C_MAP_BG, highlightthickness=0, cursor='crosshair')
        canvas.pack()

        # event bindings for zoom/pan/goal-drag
        # Zoom (Windows/macOS use delta; Linux uses Button-4/5)
        canvas.bind('<MouseWheel>',
                    lambda e, v=view: v.wheel_zoom(e.delta > 0, e.x, e.y))
        canvas.bind('<Button-4>',
                    lambda e, v=view: v.wheel_zoom(True,  e.x, e.y))
        canvas.bind('<Button-5>',
                    lambda e, v=view: v.wheel_zoom(False, e.x, e.y))

        # Pan (left-click drag) → disables follow automatically
        canvas.bind('<ButtonPress-1>',   lambda e, v=view: v.drag_start(e.x, e.y))
        canvas.bind('<B1-Motion>',        lambda e, v=view: v.drag_move(e.x, e.y))
        canvas.bind('<ButtonRelease-1>', lambda e, v=view: v.drag_end())

        # Double-click → re-enable follow
        canvas.bind('<Double-Button-1>', lambda e, v=view: v.reset_follow())

        # 2D Goal (Right-Click, Hold, Drag, Release)
        if title.startswith('LOCAL'):
            canvas.bind('<ButtonPress-3>', lambda e, v=view: self._goal_press(e, v))
            canvas.bind('<B3-Motion>', lambda e, v=view: self._goal_drag(e, v))
            canvas.bind('<ButtonRelease-3>', lambda e, v=view: self._goal_release(e, v))

        return canvas, span_var, follow_btn

    def _toggle_follow(self, view: ViewState):
        view.follow = not view.follow

    def _refresh_follow_btn(self, view: ViewState, btn: tk.Button):
        """Call every frame to keep button label/colour in sync with view.follow."""
        if view.follow:
            btn.configure(text='⊙ Follow', fg=C_IND_GREEN)
        else:
            btn.configure(text='⊙ Free',   fg=C_TEXT_DIM)

    # sensor panel

    def _build_sensor_panel(self):
        panel = tk.Frame(self.root, bg=C_WIN)
        panel.pack(fill='x', padx=8, pady=6)

        cards = [
            ('imu',   'IMU',      [('Roll',  'imu_roll'),  ('Pitch', 'imu_pitch'),
                                    ('Yaw',   'imu_yaw'),   ('ω z',   'imu_wz')]),
            ('gps',   'GPS',      [('Lat',   'gps_lat'),   ('Lon',   'gps_lon'),
                                    ('Alt',   'gps_alt'),   ('Fix',   'gps_fix')]),
            ('odom',  'ODOMETRY', [('X',     'odom_x'),    ('Y',     'odom_y'),
                                    ('θ',     'odom_th'),   ('Speed', 'odom_spd')]),
            ('enc',   'ENCODERS', [('Lin V', 'enc_lv'),    ('Ang V', 'enc_av'),
                                    ('L whl', 'enc_ls'),    ('DR θ',  'enc_th')]),
            ('lidar', 'LiDAR',    [('Points','lid_n'),     ('Min d', 'lid_md'),
                                    ('Nearest','lid_ang'),  ('Status','lid_st')]),
            ('vel',   'VELOCITY', [('Vx',    'vel_vx'),    ('Vω',    'vel_vw'),
                                    ('|V|',   'vel_spd'),   ('L–R',   'vel_diff')]),
            ('global_odom',  'GLOBAL ODOMETRY', [('X',     'global_odom_x'),    ('Y',     'global_odom_y'),
                                                ('θ',     'global_odom_th'),   ('Speed', 'global_odom_spd')]),                        
        ]

        self._svars: dict = {}
        self._inds:  dict = {}

        for col, (ckey, ctitle, rows) in enumerate(cards):
            card = tk.Frame(panel, bg=C_CARD_BG,
                            highlightthickness=1, highlightbackground=C_BORDER)
            card.grid(row=0, column=col, padx=3, sticky='nsew')
            panel.columnconfigure(col, weight=1)

            chdr = tk.Frame(card, bg=C_HEADER_BG)
            chdr.pack(fill='x')
            dot = tk.Label(chdr, text='●', font=('Courier New', 8),
                           bg=C_HEADER_BG, fg=C_IND_RED)
            dot.pack(side='left', padx=(5, 1), pady=2)
            self._inds[ckey] = dot
            tk.Label(chdr, text=ctitle, font=('Courier New', 8, 'bold'),
                     bg=C_HEADER_BG, fg='#79c0ff').pack(side='left', pady=2)

            for lbl_txt, sv_key in rows:
                row_f = tk.Frame(card, bg=C_CARD_BG)
                row_f.pack(fill='x', padx=5, pady=1)
                tk.Label(row_f, text=lbl_txt + ':', font=('Courier New', 8),
                         anchor='w', width=8, bg=C_CARD_BG,
                         fg=C_TEXT_LABEL).pack(side='left')
                sv = tk.StringVar(value='—')
                self._svars[sv_key] = sv
                tk.Label(row_f, textvariable=sv, font=('Courier New', 8, 'bold'),
                         anchor='e', bg=C_CARD_BG,
                         fg=C_TEXT_BRIGHT).pack(side='right')

    # rover drawing helpers

    def _draw_rover_footprint(self, canvas: tk.Canvas,
                               cx: float, cy: float,
                               theta: float, scale: float):
        """
        Full rover body + 4 wheels + heading arrow, centred at canvas (cx, cy).
        scale  : px / m  (pass view.scale, not a constant)
        """
        cos_t, sin_t = math.cos(theta), math.sin(theta)

        def rot(lx, ly):
            rx = lx * cos_t - ly * sin_t
            ry = lx * sin_t + ly * cos_t
            return cx + rx * scale, cy - ry * scale   # canvas y-flip

        hl, hw = ROVER_LEN / 2, ROVER_WID / 2

        # Body
        body = [rot(-hl, -hw), rot(hl, -hw), rot(hl, hw), rot(-hl, hw)]
        canvas.create_polygon([v for pt in body for v in pt],
                               fill=C_ROVER_BODY, outline=C_ROVER_EDGE, width=2)

        # Front stripe (yellow band on +x face)
        sw = 0.06
        stripe = [rot(hl-sw, -hw), rot(hl, -hw), rot(hl, hw), rot(hl-sw, hw)]
        canvas.create_polygon([v for pt in stripe for v in pt],
                               fill=C_HEADING, outline='')

        # 4 Wheels
        whl, whw = WHEEL_L / 2, WHEEL_W / 2
        for wx, wy in [( ROVER_LEN*.28,  WHEEL_LAT), (-ROVER_LEN*.28,  WHEEL_LAT),
                        ( ROVER_LEN*.28, -WHEEL_LAT), (-ROVER_LEN*.28, -WHEEL_LAT)]:
            wpts = [rot(wx-whl, wy-whw), rot(wx+whl, wy-whw),
                    rot(wx+whl, wy+whw), rot(wx-whl, wy+whw)]
            canvas.create_polygon([v for pt in wpts for v in pt],
                                   fill=C_WHEEL_FILL, outline=C_ROVER_EDGE, width=1)

        # Heading arrow
        ax, ay = rot(hl + 0.35, 0)
        canvas.create_line(cx, cy, ax, ay, fill=C_HEADING, width=2,
                           arrow='last', arrowshape=(9, 11, 4))

    def _draw_rover_marker(self, canvas: tk.Canvas,
                            cx: float, cy: float, theta: float):
        """Compact fixed-size marker for the global map (rover is sub-pixel at GPS scale)."""
        R = 8
        canvas.create_oval(cx-R, cy-R, cx+R, cy+R,
                           fill=C_ROVER_BODY, outline=C_ROVER_EDGE, width=2)
        L = 22
        canvas.create_line(cx, cy,
                           cx + L*math.cos(theta),
                           cy - L*math.sin(theta),
                           fill=C_HEADING, width=2,
                           arrow='last', arrowshape=(8, 10, 4))

    @staticmethod
    def _draw_north_arrow(canvas, cx, cy):
        r = 16
        canvas.create_line(cx, cy+r, cx, cy-r, fill=C_TEXT, width=2,
                           arrow='last', arrowshape=(6, 8, 3))
        canvas.create_text(cx, cy-r-8, text='N', fill=C_TEXT,
                           font=('Courier New', 8, 'bold'))

    # grid drawing helper

    def _draw_grid(self, canvas: tk.Canvas, view: ViewState,
                   label_fmt: str = '{:.0f}'):
        """
        Draw an adaptive grid on canvas using view's current zoom/centre.
        Major lines every 5 minor steps; labels on major lines.
        label_fmt: Python format string for world coordinate values.
        """
        x0, x1, y0, y1 = view.visible_rect()
        step = nice_grid_step(view.world_span())

        # Vertical lines (constant world-x)
        nx = math.floor(x0 / step)
        while True:
            gx = nx * step
            if gx > x1 + step:
                break
            px, _ = view.w2c(gx, 0)
            major = (int(round(gx / step)) % 5 == 0)
            canvas.create_line(px, 0, px, MAP_PX,
                               fill=C_GRID_MAJOR if major else C_GRID_MINOR)
            if major:
                canvas.create_text(
                    px, MAP_PX - 8,
                    text=label_fmt.format(gx),
                    fill=C_GRID_LABEL, font=('Courier New', 6))
            nx += 1

        # Horizontal lines (constant world-y)
        ny = math.floor(y0 / step)
        while True:
            gy = ny * step
            if gy > y1 + step:
                break
            _, py = view.w2c(0, gy)
            major = (int(round(gy / step)) % 5 == 0)
            canvas.create_line(0, py, MAP_PX, py,
                               fill=C_GRID_MAJOR if major else C_GRID_MINOR)
            if major and abs(gy) > step / 4:
                canvas.create_text(
                    8, py,
                    text=label_fmt.format(gy),
                    fill=C_GRID_LABEL, font=('Courier New', 6))
            ny += 1

    # local map drawing

    def _draw_local_map(self, snap: dict):
        c  = self.local_canvas
        lv = self._lv
        c.delete('all')
        c.create_rectangle(0, 0, MAP_PX, MAP_PX, fill=C_MAP_BG, outline='')

        # 1- update view centre (Follow mode)
        lv.apply_follow(snap['odom_x'], snap['odom_y'])

        # 2- adaptive grid in world (odom) frame
        self._draw_grid(c, lv)

        # 3-world-frame origin cross (odom start = (0, 0))
        ox, oy = lv.w2c(0.0, 0.0)
        if 0 <= ox <= MAP_PX:
            c.create_line(ox, 0, ox, MAP_PX, fill=C_GRID_ORIGIN, width=2)
        if 0 <= oy <= MAP_PX:
            c.create_line(0, oy, MAP_PX, oy, fill=C_GRID_ORIGIN, width=2)

        # 4- odom path trail (world frame, persists across frames)
        hist = snap['odom_history']
        if len(hist) >= 2:
            trail = []
            for hx, hy in hist:
                px, py = lv.w2c(hx, hy)
                trail.extend([px, py])
            if len(trail) >= 4:
                c.create_line(*trail, fill=C_ODOM_TRAIL, width=2, smooth=True)

        # 5- global odom path trail (global frame, persists across frames)
        hist = snap['global_odom_history']
        if len(hist) >= 2:
            trail = []
            for hx, hy in hist:
                px, py = lv.w2c(hx, hy)
                trail.extend([px, py])
            if len(trail) >= 4:
                c.create_line(*trail, fill=C_GPS_TRAIL, width=2, smooth=True)        

        # 6- LiDAR obstacles: transform rover-frame → world-frame → canvas
        #    This is the key non-egocentric change: obstacles sit at their
        #    actual world positions regardless of where the rover is now.
        rx   = snap['odom_x']
        ry   = snap['odom_y']
        th   = snap['odom_theta']
        cos_t, sin_t = math.cos(th), math.sin(th)
        for (lx, ly) in snap['lidar_points']:
            wx = rx + lx * cos_t - ly * sin_t
            wy = ry + lx * sin_t + ly * cos_t
            px, py = lv.w2c(wx, wy)
            if 0 <= px <= MAP_PX and 0 <= py <= MAP_PX:
                c.create_oval(px-2, py-2, px+2, py+2, fill=C_LIDAR_PT, outline='')

        # 7- Draw Local Target and A* Path
        # 7.1) Draw the temporary arrow while the user is actively dragging
        if self._goal_drag_start and self._goal_drag_curr:
            c.create_line(
                self._goal_drag_start[0], self._goal_drag_start[1],
                self._goal_drag_curr[0], self._goal_drag_curr[1],
                fill='#FFB000', width=3, arrow=tk.LAST, dash=(4,4)
            )

        # 7.2) Draw the confirmed Goal Arrow from SharedData
        tx = snap['local_target_x']
        ty = snap['local_target_y']
        tth = snap.get('local_target_theta', 0.0)# safely get theta
        
        if tx is not None and ty is not None:
            # Base of the arrow
            tpx, tpy = lv.w2c(tx, ty)
            
            # Tip of the arrow (projected out by 1.0 meter for visibility)
            arrow_len_m = 1.0 
            hx = tx + arrow_len_m * math.cos(tth)
            hy = ty + arrow_len_m * math.sin(tth)
            hpx, hpy = lv.w2c(hx, hy)
            
            # Draw heavy Nav2-style arrow
            c.create_line(tpx, tpy, hpx, hpy, fill='#FFB000', width=4, arrow=tk.LAST)
            # Draw a circle at the base
            c.create_oval(tpx-4, tpy-4, tpx+4, tpy+4, fill='#FFB000', outline='')

        # 7.3) Draw the calculated path
        l_path = snap['local_path']
        if len(l_path) > 1:
            path_coords = []
            for px, py in l_path:
                cx, cy = lv.w2c(px, py)
                path_coords.extend([cx, cy])
            c.create_line(*path_coords, fill='#3fb950', width=2, dash=(4, 2))


        # 8- Rover footprint at real world position
        rpx, rpy = lv.w2c(rx, ry)
        self._draw_rover_footprint(c, rpx, rpy, th, lv.scale)

        # 9- HUD overlays
        md  = snap['lidar_min_dist']
        deg = math.degrees(th) % 360
        c.create_text(5, 5, anchor='nw',
                      text=f"({rx:.2f}, {ry:.2f}) m",
                      fill=C_TEXT_DIM, font=('Courier New', 7))
        c.create_text(MAP_PX-5, 5, anchor='ne',
                      text=f"nearest: {md:.2f} m" if md != float('inf') else 'nearest: -- m',
                      fill=C_LIDAR_PT, font=('Courier New', 7, 'bold'))
        c.create_text(5, MAP_PX-5, anchor='sw',
                      text=f'hdg  {deg:.1f}°',
                      fill=C_TEXT_DIM, font=('Courier New', 7))
        c.create_text(MAP_PX-5, MAP_PX-5, anchor='se',
                      text=f"pts: {snap['lidar_num_points']}",
                      fill=C_TEXT_DIM, font=('Courier New', 7))

        # Axis direction labels near the rover (clamped to canvas)
        ax_px = min(max(rpx + 12, 5), MAP_PX - 30)
        ax_py = min(max(rpy,      5), MAP_PX - 10)
        c.create_text(ax_px, ax_py, text='→ x', fill=C_TEXT_DIM,
                      font=('Courier New', 6), anchor='w')

        # 10- Span label + Follow button state
        self._lv_span_var.set(f'{_fmt_metres(lv.world_span())} across')
        self._refresh_follow_btn(lv, self._lv_follow_btn)

    # global map drawing

    def _draw_global_map(self, snap: dict):
        c  = self.global_canvas
        gv = self._gv
        c.delete('all')
        c.create_rectangle(0, 0, MAP_PX, MAP_PX, fill=C_MAP_BG, outline='')

        lat0 = snap['gps_origin_lat']
        lon0 = snap['gps_origin_lon']

        # Current GPS position in metres from origin
        c_east = c_north = 0.0
        if lat0 is not None:
            c_east, c_north = gps_to_metres(
                snap['gps_lat'], snap['gps_lon'], lat0, lon0)
            gv.apply_follow(c_east, c_north)

        # 1- Adaptive grid
        self._draw_grid(c, gv, label_fmt='{:.0f}m')

        # 2- Origin cross (first GPS fix = world origin)
        ox, oy = gv.w2c(0.0, 0.0)
        if 0 <= ox <= MAP_PX:
            c.create_line(ox, 0, ox, MAP_PX, fill=C_GRID_ORIGIN, width=1)
        if 0 <= oy <= MAP_PX:
            c.create_line(0, oy, MAP_PX, oy, fill=C_GRID_ORIGIN, width=1)

        # 3- No-fix placeholder
        if lat0 is None or lon0 is None:
            c.create_text(MAP_PX//2, MAP_PX//2 - 14,
                          text='Waiting for GPS fix…',
                          fill=C_TEXT_DIM, font=('Courier New', 11))
            c.create_text(MAP_PX//2, MAP_PX//2 + 10,
                          text='(no NavSatFix received)',
                          fill=C_TEXT_DIM, font=('Courier New', 8))
            self._draw_north_arrow(c, MAP_PX-22, 22)
            self._gv_span_var.set(f'{_fmt_metres(gv.world_span())} across')
            self._refresh_follow_btn(gv, self._gv_follow_btn)
            return

        # 4- GPS trail
        hist = snap['gps_history']
        if len(hist) >= 2:
            trail = []
            for la, lo in hist:
                e, n_ = gps_to_metres(la, lo, lat0, lon0)
                px, py = gv.w2c(e, n_)
                trail.extend([px, py])
            if len(trail) >= 4:
                c.create_line(*trail, fill=C_GPS_TRAIL, width=2, smooth=True)

        # 5- Global waypoints
        for i, (glat, glon) in enumerate(snap['global_goals']):
            e, n_ = gps_to_metres(glat, glon, lat0, lon0)
            gx, gy = gv.w2c(e, n_)
            if 0 < gx < MAP_PX and 0 < gy < MAP_PX:
                r = 9
                c.create_polygon(gx, gy-r,
                                  gx + r*.7, gy + r*.5,
                                  gx - r*.7, gy + r*.5,
                                  fill=C_GOAL_FILL, outline=C_GOAL_OUTLINE, width=1)
                c.create_text(gx, gy-r-8, text=f'WP{i+1}',
                              fill=C_GOAL_FILL, font=('Courier New', 7, 'bold'))

        # 6- Rover marker at current GPS position
        gpx, gpy = gv.w2c(c_east, c_north)
        if 0 < gpx < MAP_PX and 0 < gpy < MAP_PX:
            self._draw_rover_marker(c, gpx, gpy, snap['odom_theta'])

        # 7- Coordinate readout (top-left corner)
        fix_txt = _GPS_FIX_TXT.get(snap['gps_status'], '?')
        fix_clr = _GPS_FIX_CLR.get(snap['gps_status'], C_IND_RED)
        for i, (txt, clr) in enumerate([
            (f"Lat  {snap['gps_lat']:.7f}°",  C_TEXT_DIM),
            (f"Lon  {snap['gps_lon']:.7f}°",  C_TEXT_DIM),
            (f"Fix  {fix_txt}",               fix_clr),
            (f"Alt  {snap['gps_alt']:.1f} m", C_TEXT_DIM),
        ]):
            c.create_text(6, 7 + i*13, anchor='nw', text=txt,
                          fill=clr, font=('Courier New', 7))

        # 8- Scale bar
        sb_m  = nice_grid_step(gv.world_span(), target_lines=4)
        sb_px = sb_m * gv.scale
        if sb_px > 10:
            sx0, sy0 = MAP_PX - 10 - sb_px, MAP_PX - 12
            c.create_line(sx0, sy0, sx0+sb_px, sy0, fill=C_TEXT_DIM, width=2)
            for xx in (sx0, sx0+sb_px):
                c.create_line(xx, sy0-3, xx, sy0+3, fill=C_TEXT_DIM)
            c.create_text(sx0+sb_px/2, sy0-8,
                          text=_fmt_metres(sb_m),
                          fill=C_TEXT_DIM, font=('Courier New', 6))

        self._draw_north_arrow(c, MAP_PX-22, 22)

        # 9- Span label + Follow button state
        self._gv_span_var.set(f'{_fmt_metres(gv.world_span())} across')
        self._refresh_follow_btn(gv, self._gv_follow_btn)

    # sensor panel update

    def _update_sensor_panel(self, snap: dict):
        def sv(k, val):
            if k in self._svars:
                self._svars[k].set(val)

        self._inds['imu'].configure(
            fg=indicator_colour(snap['imu_active'],   snap['imu_stamp']))
        self._inds['gps'].configure(
            fg=indicator_colour(snap['gps_active'],   snap['gps_stamp']))
        self._inds['odom'].configure(
            fg=indicator_colour(snap['odom_active'],  snap['odom_stamp']))
        self._inds['enc'].configure(
            fg=indicator_colour(snap['enc_active'],   snap['enc_stamp']))
        self._inds['lidar'].configure(
            fg=indicator_colour(snap['lidar_active'], snap['lidar_stamp']))
        self._inds['vel'].configure(
            fg=indicator_colour(snap['odom_active'],  snap['odom_stamp']))
        self._inds['global_odom'].configure(
            fg=indicator_colour(snap['global_odom_active'], snap['global_odom_stamp']))

        # IMU
        sv('imu_roll',  f"{math.degrees(snap['imu_roll']):+.1f}°")
        sv('imu_pitch', f"{math.degrees(snap['imu_pitch']):+.1f}°")
        sv('imu_yaw',   f"{math.degrees(snap['imu_yaw']):+.1f}°")
        sv('imu_wz',    f"{snap['imu_ang_vel_z']:+.3f} r/s")

        # GPS
        sv('gps_lat', f"{snap['gps_lat']:.8f}°")
        sv('gps_lon', f"{snap['gps_lon']:.8f}°")
        sv('gps_alt', f"{snap['gps_alt']:.1f} m")
        sv('gps_fix', _GPS_FIX_TXT.get(snap['gps_status'], '?'))

        # Odometry
        sv('odom_x',   f"{snap['odom_x']:.3f} m")
        sv('odom_y',   f"{snap['odom_y']:.3f} m")
        sv('odom_th',  f"{math.degrees(snap['odom_theta']):+.1f}°")
        spd = math.hypot(snap['odom_vx'], snap['odom_vy'])
        sv('odom_spd', f"{spd:.3f} m/s")

        # Global Odometry
        sv('global_odom_x',   f"{snap['global_odom_x']:.3f} m")
        sv('global_odom_y',   f"{snap['global_odom_y']:.3f} m")
        sv('global_odom_th',  f"{math.degrees(snap['global_odom_theta']):+.1f}°")
        spd = math.hypot(snap['global_odom_vx'], snap['global_odom_vy'])
        sv('global_odom_spd', f"{spd:.3f} m/s")

        # Encoders
        sv('enc_lv', f"{snap['enc_vx']:+.3f} m/s")
        sv('enc_av', f"{snap['enc_vtheta']:+.4f} r/s")
        sv('enc_ls', f"{snap['enc_left_speed']:+.3f} m/s")
        sv('enc_th', f"{math.degrees(snap['enc_theta']):+.1f}°")

        # LiDAR
        sv('lid_n',  str(snap['lidar_num_points']))
        md = snap['lidar_min_dist']
        sv('lid_md', f'{md:.2f} m' if md != float('inf') else '-- m')
        if snap['lidar_points']:
            nearest = min(snap['lidar_points'], key=lambda p: p[0]**2 + p[1]**2)
            sv('lid_ang', f"{math.degrees(math.atan2(nearest[1], nearest[0])):.0f}°")
        else:
            sv('lid_ang', '--')
        sv('lid_st', 'Active' if snap['lidar_active'] else 'Inactive')

        # Velocity
        sv('vel_vx',   f"{snap['odom_vx']:+.3f} m/s")
        sv('vel_vw',   f"{snap['odom_vtheta']:+.3f} r/s")
        sv('vel_spd',  f"{spd:.3f} m/s")
        diff = snap['enc_left_speed'] - snap['enc_right_speed']
        sv('vel_diff', f"{diff:+.3f} m/s")

    # Main update loop 

    def _update(self):
        snap = self.data.snapshot()
        self._draw_global_map(snap)
        self._draw_local_map(snap)
        self._update_sensor_panel(snap)
        self._clock_var.set(time.strftime('%H:%M:%S'))
        self.root.after(UPDATE_MS, self._update)



if __name__ == '__main__':
    shared = SharedData()

    #### GPS waypoints
    with shared._lock:
        shared.global_goals = [
            # (30.0812120422, 31.2961983329)
            # (30.0811119783, 31.2962010261)
            # (30.081102905, 31.2960926525)   
        ]

    # Start ROS Sensor Thread
    threading.Thread(target=run_sensor_node, args=(shared,),
                     daemon=True, name='ros_sensor_hub').start()
    
    # Start Local Planner Thread
    threading.Thread(target=run_planner_node, args=(shared,),
                     daemon=True, name='local_planner_worker').start()
    
    root = tk.Tk()
    app  = RobotNavigationGUI(root, shared)
    root.mainloop()