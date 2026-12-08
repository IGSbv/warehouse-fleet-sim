#!/usr/bin/env python3
"""Realistic warehouse-floor run for the Gazebo GUI, with reliability measurement.

Not a CI test.  On top of a running 5-robot simulation it adds what a real
floor has, then runs rounds of delivery jobs and measures the job success rate.

  * clutter    pallets, a box stack, a cart, a bin: static, not in the map
  * people     4 walkers with their own patterns (crossing, aisle walking,
               standing for 25 s in an aisle, working along a corridor wall).  They pause
               when a robot is close in front and turn back after 8 s.
  * AGVs       2 vehicles of "another vendor": not part of the fleet, no
               communication.  They shuttle along a lane and stop (scanner)
               when anything is within 1 m ahead; after 12 s they turn back.
  * jobs       rounds of 10 jobs (2 per robot, pickup -> drop-off) drawn at
               random from 15 stations; robots' first jobs are released
               ``--stagger`` s apart, a robot gets its 2nd job when the 1st
               finishes, then returns to its parking spot.

A job succeeds when the robot reports success within ``--job-timeout`` s and,
while it was on that job, it caused no contact: no robot-robot overlap and no
contact in which it was driving (>0.05 m/s) toward a person, AGV or clutter
(same rules as tools/dynamic_obstacle_test.py).  A person or AGV walking into a
stopped robot is logged but is not the robot's fault.

  python3 tools/floor_demo.py run --jobs 300 --out tools/floor_results/<stamp>
  python3 tools/floor_demo.py watch --log <launch log> --summary <out>/summary.json
"""
import argparse
import json
import math
import random
import re
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'warehouse_navigation'))
from warehouse_navigation.grid_map import static_clearance  # noqa: E402

ROBOTS = [f'robot_{i}' for i in range(1, 6)]
ROBOT_HALF = (0.29, 0.23)
MOVING_SPEED = 0.05
CONTACT_CLEAR = 0.02

# name: (xmin, xmax, ymin, ymax, height, rgb)
CLUTTER = {
    'pallet_a': (-0.5, 0.5, -0.775, -0.275, 1.0, (0.55, 0.35, 0.15)),
    'pallet_b': (2.5, 3.5, 1.925, 2.425, 1.0, (0.55, 0.35, 0.15)),
    'boxes_c': (-5.85, -5.35, 5.15, 5.65, 0.9, (0.8, 0.65, 0.4)),
    'cart_d': (6.42, 6.92, -1.0, 0.0, 0.9, (0.5, 0.5, 0.55)),
    'bin_e': (-3.0, -2.6, -3.45, -3.05, 0.8, (0.2, 0.3, 0.7)),
    'stack_f': (4.6, 5.1, -5.9, -5.4, 1.2, (0.8, 0.65, 0.4)),
}

# name: (rgb, speed m/s, [(x, y, dwell_s), ...]) walked back and forth.
PEOPLE = {  # routes are loops (two points = back and forth)
    'ped_picker': ((0.9, 0.1, 0.1), 0.50, [(0.0, -5.4, 2.0), (0.0, -3.3, 2.0)]),
    # Keeps right like the robots: east along the south half, west along the
    # north half (clear of pallet_a), looping round the aisle.
    'ped_aisle': ((1.0, 0.55, 0.0), 0.35, [(4.0, -1.75, 1.0), (4.0, -1.1, 3.0), (-4.5, -1.1, 1.0),
                                           (-4.5, -1.75, 3.0)]),
    'ped_loiter': ((0.6, 0.2, 0.8), 0.30, [(-2.0, 1.35, 25.0), (1.0, 1.35, 25.0)]),
    # Works along the wall side of the east corridor (robots use the rack side).
    'ped_corridor': ((0.1, 0.7, 0.2), 0.40, [(6.55, 3.5, 4.0), (6.55, 0.6, 4.0)]),
}
PERSON_RADIUS = 0.25

# name: (rgb, speed, y of lane, x_min, x_max)
AGVS = {
    'agv_north': ((0.95, 0.8, 0.1), 0.40, 5.0, -4.5, 4.5),
    'agv_south': ((0.95, 0.8, 0.1), 0.35, -4.9, 1.0, 5.0),
}
AGV_HALF = (0.35, 0.25)

STATIONS = [(-4.0, 4.2), (-1.0, 4.2), (2.0, 4.2), (4.5, 4.2), (-3.5, 1.0), (0.5, 1.7), (4.2, 1.0),
            (-4.0, -1.7), (-1.8, -1.0), (2.5, -1.7), (-4.5, -3.8), (1.5, -3.8), (4.0, -3.8),
            (-5.95, 1.35), (5.95, -2.0)]

PERSON_SDF = """<?xml version="1.0"?>
<sdf version="1.6"><model name="{name}"><static>false</static>
<link name="body"><inertial><mass>70.0</mass>
<inertia><ixx>50.0</ixx><iyy>50.0</iyy><izz>2.2</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
<collision name="collision"><geometry><cylinder><radius>0.25</radius><length>1.7</length></cylinder></geometry>
<surface><friction><ode><mu>0.0</mu><mu2>0.0</mu2></ode></friction></surface></collision>
<visual name="visual"><geometry><cylinder><radius>0.25</radius><length>1.7</length></cylinder></geometry>
<material><ambient>{r} {g} {b} 1</ambient><diffuse>{r} {g} {b} 1</diffuse></material></visual></link>
<plugin name="{name}_move" filename="libgazebo_ros_planar_move.so">
<ros><namespace>/{name}</namespace></ros><update_rate>50</update_rate><publish_rate>25</publish_rate>
<publish_odom>true</publish_odom><publish_odom_tf>false</publish_odom_tf>
<odometry_frame>{name}/odom</odometry_frame><robot_base_frame>{name}/body</robot_base_frame>
</plugin></model></sdf>"""

AGV_SDF = """<?xml version="1.0"?>
<sdf version="1.6"><model name="{name}"><static>false</static>
<link name="body"><inertial><mass>120.0</mass>
<inertia><ixx>10.0</ixx><iyy>10.0</iyy><izz>10.0</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
<collision name="collision"><geometry><box><size>0.7 0.5 0.45</size></box></geometry>
<surface><friction><ode><mu>0.0</mu><mu2>0.0</mu2></ode></friction></surface></collision>
<visual name="visual"><geometry><box><size>0.7 0.5 0.45</size></box></geometry>
<material><ambient>{r} {g} {b} 1</ambient><diffuse>{r} {g} {b} 1</diffuse></material></visual>
<visual name="beacon"><pose>0.25 0 0.3 0 0 0</pose><geometry><cylinder><radius>0.05</radius><length>0.15</length></cylinder></geometry>
<material><ambient>1 0.3 0 1</ambient><diffuse>1 0.3 0 1</diffuse></material></visual></link>
<plugin name="{name}_move" filename="libgazebo_ros_planar_move.so">
<ros><namespace>/{name}</namespace></ros><update_rate>50</update_rate><publish_rate>25</publish_rate>
<publish_odom>true</publish_odom><publish_odom_tf>false</publish_odom_tf>
<odometry_frame>{name}/odom</odometry_frame><robot_base_frame>{name}/body</robot_base_frame>
</plugin></model></sdf>"""

BOX_SDF = """<?xml version="1.0"?>
<sdf version="1.6"><model name="{name}"><static>true</static>
<link name="body"><collision name="collision"><geometry><box><size>{sx} {sy} {sz}</size></box></geometry></collision>
<visual name="visual"><geometry><box><size>{sx} {sy} {sz}</size></box></geometry>
<material><ambient>{r} {g} {b} 1</ambient><diffuse>{r} {g} {b} 1</diffuse></material></visual></link>
</model></sdf>"""


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def rect_point_gap(px, py, pose, half):
    """Signed distance from a point to an oriented rectangle (negative inside)."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = px - x, py - y
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    ox, oy = abs(lx) - half[0], abs(ly) - half[1]
    if ox <= 0.0 and oy <= 0.0:
        return max(ox, oy)
    return math.hypot(max(ox, 0.0), max(oy, 0.0))


def rect_outline(pose, half, n=8):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for i in range(n):
        f = -1.0 + 2.0 * i / (n - 1)
        for lx, ly in ((f * half[0], half[1]), (f * half[0], -half[1]),
                       (half[0], f * half[1]), (-half[0], f * half[1])):
            pts.append((x + c * lx - s * ly, y + s * lx + c * ly))
    return pts


def rect_rect_gap(pose_a, half_a, pose_b, half_b):
    gap_ab = min(rect_point_gap(px, py, pose_b, half_b) for px, py in rect_outline(pose_a, half_a))
    gap_ba = min(rect_point_gap(px, py, pose_a, half_a) for px, py in rect_outline(pose_b, half_b))
    return min(gap_ab, gap_ba)


def box_pose(box):
    xmin, xmax, ymin, ymax = box[:4]
    return ((xmin + xmax) / 2, (ymin + ymax) / 2, 0.0), ((xmax - xmin) / 2, (ymax - ymin) / 2)


def moving_toward(pose, speed, tx, ty):
    if abs(speed) <= MOVING_SPEED:
        return False
    hx, hy = math.cos(pose[2]) * speed, math.sin(pose[2]) * speed
    return hx * (tx - pose[0]) + hy * (ty - pose[1]) > 0.0


def wilson_lower(successes, n, z=1.6449):
    """One-sided 95% lower confidence bound (Wilson score) for a success rate."""
    if n == 0:
        return 0.0
    p = successes / n
    denominator = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - margin) / denominator


def clopper_pearson_lower(successes, n, alpha=0.05):
    """Exact one-sided lower bound; for zero failures it is alpha**(1/n)."""
    if n == 0:
        return 0.0
    if successes == n:
        return alpha ** (1.0 / n)
    lo, hi = 0.0, successes / n
    for _ in range(60):
        mid = (lo + hi) / 2
        # P(X >= successes | p = mid)
        tail = sum(math.comb(n, k) * mid ** k * (1 - mid) ** (n - k) for k in range(successes, n + 1))
        lo, hi = (mid, hi) if tail < alpha else (lo, mid)
    return lo


def run(args):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from gazebo_msgs.srv import SpawnEntity
    from warehouse_interfaces.msg import Task, TaskResult
    from warehouse_interfaces.srv import AssignTask

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs_file = (out_dir / 'jobs.jsonl').open('a')
    trace_file = (out_dir / 'trace.jsonl').open('a')
    rng = random.Random(args.seed)

    class Floor(Node):
        def __init__(self):
            super().__init__('floor_demo')
            self.robot = {}                 # name -> (x, y, yaw, speed)
            self.people = {n: dict(pose=None, leg=1, dwell_until=0.0, blocked_since=None, detour=None,
                                   pub=self.create_publisher(Twist, f'/{n}/cmd_vel', 10)) for n in PEOPLE}
            self.agvs = {n: dict(pose=None, direction=1, blocked_since=None, speed=0.0,
                                 pub=self.create_publisher(Twist, f'/{n}/cmd_vel', 10)) for n in AGVS}
            for n in PEOPLE:
                self.create_subscription(Odometry, f'/{n}/odom', lambda m, n=n: self._mover_odom(self.people[n], m),
                                         qos_profile_sensor_data)
            for n in AGVS:
                self.create_subscription(Odometry, f'/{n}/odom', lambda m, n=n: self._mover_odom(self.agvs[n], m),
                                         qos_profile_sensor_data)
            for r in ROBOTS:
                self.create_subscription(Odometry, f'/{r}/odom', lambda m, r=r: self._robot_odom(r, m),
                                         qos_profile_sensor_data)
                self.create_subscription(TaskResult, f'/{r}/task_result', self._result, 10)
            self.client = self.create_client(AssignTask, '/fleet/assign_task')
            self.spawner = self.create_client(SpawnEntity, '/spawn_entity')
            self.stamp = time.strftime('%H%M%S')
            self.jobs = {}                  # task_id -> record
            self.active = {}                # robot -> task_id
            self.queue = {r: deque() for r in ROBOTS}
            self.release_at = {r: 0.0 for r in ROBOTS}
            self.round = 0
            self.round_jobs = []
            self.rounds = []
            self.contacts_open = {}
            self.events = []
            self.total_target = args.jobs
            self.started = False            # timers run while spawning: no jobs before the world is ready
            self.next_round_at = None
            self.create_timer(0.05, self._move_people)
            self.create_timer(0.05, self._move_agvs)
            self.create_timer(0.02, self._check_contacts)
            self.create_timer(0.5, self._manage_jobs)
            self.create_timer(1.0, self._trace)

        # ------------------------------------------------------------ world
        def _mover_odom(self, entry, m):
            p = m.pose.pose
            entry['pose'] = (p.position.x, p.position.y, yaw_of(p.orientation))

        def _robot_odom(self, r, m):
            p = m.pose.pose
            self.robot[r] = (p.position.x, p.position.y, yaw_of(p.orientation), m.twist.twist.linear.x)

        def _spawn(self, name, xml, x, y, z, yaw=0.0):
            req = SpawnEntity.Request(name=name, xml=xml)
            req.initial_pose.position.x, req.initial_pose.position.y, req.initial_pose.position.z = x, y, z
            req.initial_pose.orientation.z, req.initial_pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            future = self.spawner.call_async(req)
            rclpy.spin_until_future_complete(self, future, timeout_sec=20.0)
            result = future.result()
            print(f'spawn {name}: {result.status_message if result else "no response"}', flush=True)

        def spawn_world(self):
            if not self.spawner.wait_for_service(timeout_sec=30.0):
                raise RuntimeError('/spawn_entity unavailable: is Gazebo running?')
            for name, (xmin, xmax, ymin, ymax, h, (r, g, b)) in CLUTTER.items():
                xml = BOX_SDF.format(name=name, sx=xmax - xmin, sy=ymax - ymin, sz=h, r=r, g=g, b=b)
                self._spawn(name, xml, (xmin + xmax) / 2, (ymin + ymax) / 2, h / 2)
            for name, ((r, g, b), _speed, route) in PEOPLE.items():
                self._spawn(name, PERSON_SDF.format(name=name, r=r, g=g, b=b), route[0][0], route[0][1], 0.86)
            for name, ((r, g, b), _speed, lane_y, x_min, _x_max) in AGVS.items():
                self._spawn(name, AGV_SDF.format(name=name, r=r, g=g, b=b), x_min, lane_y, 0.23)

        def _bodies_near(self, x, y, ux, uy, ahead, lateral, exclude=None):
            things = [(rx, ry) for rx, ry, _yaw, _v in self.robot.values()]
            things += [p['pose'][:2] for n, p in self.people.items() if p['pose'] and n != exclude]
            things += [a['pose'][:2] for n, a in self.agvs.items() if a['pose'] and n != exclude]
            for tx, ty in things:
                along = (tx - x) * ux + (ty - y) * uy
                across = abs(-(tx - x) * uy + (ty - y) * ux)
                if 0.0 < along < ahead and across < lateral:
                    return True
            return False

        def _move_people(self):
            now = time.monotonic()
            for name, person in self.people.items():
                cmd = Twist()
                pose = person['pose']
                _rgb, speed, route = PEOPLE[name]
                if pose is not None and now >= person['dwell_until']:
                    tx, ty, dwell = route[person['leg']]
                    if person['detour'] is not None:
                        tx, ty = person['detour']
                        if math.hypot(tx - pose[0], ty - pose[1]) < 0.08:
                            person['detour'] = None
                            tx, ty, dwell = route[person['leg']]
                    ex, ey = tx - pose[0], ty - pose[1]
                    dist = math.hypot(ex, ey)
                    if dist < 0.05 and person['detour'] is None:
                        person['leg'] = (person['leg'] + 1) % len(route)
                        person['dwell_until'] = now + dwell
                    else:
                        ux, uy = ex / dist, ey / dist
                        if self._bodies_near(pose[0], pose[1], ux, uy, 0.85, 0.55, exclude=name):
                            person['blocked_since'] = person['blocked_since'] or now
                            waited = now - person['blocked_since']
                            if waited > 4.0 and person['detour'] is None:
                                # Like a real person: step sideways around it.
                                person['detour'] = self._side_step(name, pose, ux, uy)
                            elif waited > 8.0:
                                previous = (person['leg'] - 1) % len(route)
                                px, py, _ = route[previous]
                                if math.hypot(px - pose[0], py - pose[1]) > 0.3:
                                    person['leg'] = previous      # walk back the way they came
                                else:
                                    # Already at that end: wait a little, then try again.
                                    person['dwell_until'] = now + 5.0
                                person['blocked_since'] = None
                                person['detour'] = None
                        else:
                            person['blocked_since'] = None
                            vx, vy = speed * ux, speed * uy
                            c, s = math.cos(pose[2]), math.sin(pose[2])
                            cmd.linear.x, cmd.linear.y = c * vx + s * vy, -s * vx + c * vy
                            cmd.angular.z = -2.0 * pose[2]
                person['pub'].publish(cmd)

        def _free_spot(self, x, y, exclude):
            if static_clearance(x, y) < PERSON_RADIUS + 0.05:
                return False
            for xmin, xmax, ymin, ymax, *_ in CLUTTER.values():
                if xmin - 0.35 <= x <= xmax + 0.35 and ymin - 0.35 <= y <= ymax + 0.35:
                    return False
            things = [(rx, ry) for rx, ry, _yaw, _v in self.robot.values()]
            things += [p['pose'][:2] for n, p in self.people.items() if p['pose'] and n != exclude]
            things += [a['pose'][:2] for a in self.agvs.values() if a['pose']]
            return all(math.hypot(tx - x, ty - y) > 0.75 for tx, ty in things)

        def _side_step(self, name, pose, ux, uy):
            # Sideways first, then sideways-and-back (a person makes room).
            for side, back in ((0.6, 0.0), (-0.6, 0.0), (0.4, 0.0), (-0.4, 0.0),
                               (0.6, 0.5), (-0.6, 0.5), (0.0, 0.8)):
                x = pose[0] - uy * side - ux * back
                y = pose[1] + ux * side - uy * back
                if self._free_spot(x, y, name):
                    return (x, y)
            return None

        def _move_agvs(self):
            now = time.monotonic()
            for name, agv in self.agvs.items():
                cmd = Twist()
                pose = agv['pose']
                _rgb, speed, lane_y, x_min, x_max = AGVS[name]
                if pose is not None:
                    d = agv['direction']
                    want_yaw = 0.0 if d > 0 else math.pi
                    yaw_err = math.atan2(math.sin(want_yaw - pose[2]), math.cos(want_yaw - pose[2]))
                    if (d > 0 and pose[0] >= x_max) or (d < 0 and pose[0] <= x_min):
                        agv['direction'] = -d
                    elif abs(yaw_err) > 0.15:
                        cmd.angular.z = max(-0.8, min(0.8, 2.0 * yaw_err))
                    elif self._bodies_near(pose[0], pose[1], float(d), 0.0, 1.0 + AGV_HALF[0], 0.6, exclude=name):
                        agv['blocked_since'] = agv['blocked_since'] or now
                        if now - agv['blocked_since'] > 12.0:
                            agv['direction'] = -d
                            agv['blocked_since'] = None
                    else:
                        agv['blocked_since'] = None
                        cmd.linear.x = speed
                        cmd.linear.y = max(-0.2, min(0.2, -1.5 * (pose[1] - lane_y) * (1 if d > 0 else -1)))
                        cmd.angular.z = 2.0 * yaw_err
                agv['speed'] = cmd.linear.x
                agv['pub'].publish(cmd)

        # ------------------------------------------------------------ contacts
        def _contact(self, key, gap, kind, robots, detail):
            if gap < 0.0 and key not in self.contacts_open:
                self.contacts_open[key] = kind
                event = dict(t=round(time.monotonic(), 2), kind=kind, pair=key, robots=robots, detail=detail)
                self.events.append(event)
                for r in robots:
                    tid = self.active.get(r)
                    if tid and kind in ('robot_caused', 'robot_robot'):
                        self.jobs[tid]['contacts'].append(event)
                print(f'CONTACT {kind} {key} {detail}', flush=True)
            elif gap > CONTACT_CLEAR:
                self.contacts_open.pop(key, None)

        def _check_contacts(self):
            robots = {r: v for r, v in self.robot.items()}
            for r, (x, y, yaw, v) in robots.items():
                pose = (x, y, yaw)
                for n, p in self.people.items():
                    if p['pose'] is None or math.hypot(p['pose'][0] - x, p['pose'][1] - y) > 1.2:
                        continue
                    gap = rect_point_gap(p['pose'][0], p['pose'][1], pose, ROBOT_HALF) - PERSON_RADIUS
                    kind = 'robot_caused' if moving_toward(pose, v, *p['pose'][:2]) else 'obstacle_hit'
                    self._contact(f'{r}-{n}', gap, kind, [r], dict(robot_speed=round(v, 3)))
                for n, a in self.agvs.items():
                    if a['pose'] is None or math.hypot(a['pose'][0] - x, a['pose'][1] - y) > 1.5:
                        continue
                    gap = rect_rect_gap(pose, ROBOT_HALF, a['pose'], AGV_HALF)
                    kind = 'robot_caused' if moving_toward(pose, v, *a['pose'][:2]) else 'obstacle_hit'
                    self._contact(f'{r}-{n}', gap, kind, [r], dict(robot_speed=round(v, 3), agv_speed=a['speed']))
                for n, box in CLUTTER.items():
                    bpose, bhalf = box_pose(box)
                    if math.hypot(bpose[0] - x, bpose[1] - y) > 2.0:
                        continue
                    gap = rect_rect_gap(pose, ROBOT_HALF, bpose, bhalf)
                    kind = 'robot_caused' if abs(v) > MOVING_SPEED else 'obstacle_hit'
                    self._contact(f'{r}-{n}', gap, kind, [r], dict(robot_speed=round(v, 3)))
            names = sorted(robots)
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    pa, pb = robots[a], robots[b]
                    if math.hypot(pa[0] - pb[0], pa[1] - pb[1]) > 1.0:
                        continue
                    gap = rect_rect_gap(pa[:3], ROBOT_HALF, pb[:3], ROBOT_HALF)
                    self._contact(f'{a}-{b}', gap, 'robot_robot', [a, b],
                                  dict(speeds=[round(pa[3], 3), round(pb[3], 3)]))

        def _trace(self):
            if not self.started:
                return
            row = dict(t=round(time.monotonic(), 1),
                       robots={r: [round(v[0], 2), round(v[1], 2), round(v[3], 2), self.active.get(r, '')]
                               for r, v in self.robot.items()},
                       movers={n: [round(e['pose'][0], 2), round(e['pose'][1], 2)]
                               for n, e in list(self.people.items()) + list(self.agvs.items()) if e['pose']})
            trace_file.write(json.dumps(row) + '\n')
            trace_file.flush()

        # ------------------------------------------------------------ jobs
        def _new_round(self):
            self.round += 1
            self.round_jobs = []
            for r in ROBOTS:
                for k in range(2):
                    while True:
                        pickup, dropoff = rng.sample(STATIONS, 2)
                        if math.hypot(pickup[0] - dropoff[0], pickup[1] - dropoff[1]) >= 3.0:
                            break
                    tid = f'r{self.round:03d}_{r}_{k + 1}_{self.stamp}'
                    self.jobs[tid] = dict(task_id=tid, robot=r, round=self.round, pickup=pickup, dropoff=dropoff,
                                          assigned=None, finished=None, outcome=None, contacts=[], message='')
                    self.queue[r].append(tid)
                    self.round_jobs.append(tid)
            # A warehouse system releases work continuously, not to the whole
            # fleet in the same instant: stagger each robot's first job.
            now = time.monotonic()
            for i, r in enumerate(ROBOTS):
                self.release_at[r] = now + args.stagger * i
            print(f'ROUND {self.round}: {len(self.round_jobs)} jobs queued', flush=True)

        def _assign(self, r, tid):
            job = self.jobs[tid]
            task = Task()
            task.task_id = tid
            for pose, (x, y) in ((task.pickup_pose, job['pickup']), (task.dropoff_pose, job['dropoff'])):
                pose.header.frame_id = f'{r}/odom'
                pose.pose.position.x, pose.pose.position.y = float(x), float(y)
                pose.pose.orientation.w = 1.0
            task.priority = 100
            job['assigned'] = time.monotonic()
            self.active[r] = tid
            future = self.client.call_async(AssignTask.Request(task=task, robot_id=r))

            def done(f, tid=tid):
                res = f.result()
                if not (res and res.accepted):
                    self._finish(tid, 'rejected', res.message if res else 'no response')
            future.add_done_callback(done)
            print(f'assign {tid}: {job["pickup"]} -> {job["dropoff"]}', flush=True)

        def _finish(self, tid, outcome, message):
            job = self.jobs[tid]
            if job['outcome'] is not None:
                return
            job['finished'] = time.monotonic()
            job['duration_s'] = round(job['finished'] - job['assigned'], 1)
            ok = outcome == 'succeeded' and not job['contacts']
            job['outcome'] = 'success' if ok else ('contact' if outcome == 'succeeded' else outcome)
            job['message'] = message
            if self.active.get(job['robot']) == tid:
                del self.active[job['robot']]
            jobs_file.write(json.dumps({k: v for k, v in job.items() if k not in ('assigned', 'finished')}) + '\n')
            jobs_file.flush()
            print(f'result {tid}: {job["outcome"]} in {job["duration_s"]} s {message}', flush=True)
            self._write_summary()

        def _result(self, m):
            if m.task_id in self.jobs:
                self._finish(m.task_id, 'succeeded' if m.outcome == TaskResult.SUCCEEDED else 'failed', m.message)

        def _manage_jobs(self):
            now = time.monotonic()
            if not self.started or not self.client.service_is_ready():
                return
            for tid in list(self.active.values()):
                job = self.jobs[tid]
                if now - job['assigned'] > args.job_timeout:
                    self._finish(tid, 'timeout', f'no result after {args.job_timeout:.0f} s')
            for r in ROBOTS:
                if r not in self.active and self.queue[r] and now >= self.release_at[r]:
                    self._assign(r, self.queue[r].popleft())
            finished = [t for t in self.round_jobs if self.jobs[t]['outcome'] is not None]
            if self.round_jobs and len(finished) == len(self.round_jobs) and self.next_round_at is None:
                ok = sum(self.jobs[t]['outcome'] == 'success' for t in self.round_jobs)
                self.rounds.append(dict(round=self.round, ok=ok, of=len(self.round_jobs)))
                print(f'ROUND {self.round} done: {ok}/{len(self.round_jobs)} jobs succeeded', flush=True)
                self._write_summary()
                self.next_round_at = now + 8.0
            done_jobs = sum(1 for j in self.jobs.values() if j['outcome'] is not None)
            if self.next_round_at is not None and now >= self.next_round_at:
                if done_jobs >= self.total_target:
                    print('TARGET REACHED', flush=True)
                    raise SystemExit(0)
                self.next_round_at = None
                self._new_round()

        def _write_summary(self):
            done = [j for j in self.jobs.values() if j['outcome'] is not None]
            ok = sum(j['outcome'] == 'success' for j in done)
            n = len(done)
            failures = [dict(task_id=j['task_id'], outcome=j['outcome'], message=j['message'],
                             contacts=j['contacts']) for j in done if j['outcome'] != 'success']
            summary = dict(jobs=n, succeeded=ok, rate=round(ok / n, 4) if n else None,
                           lower_95_exact=round(clopper_pearson_lower(ok, n), 4) if n else None,
                           lower_95_wilson=round(wilson_lower(ok, n), 4) if n else None,
                           rounds=self.rounds, rounds_10_of_10=sum(r['ok'] == r['of'] for r in self.rounds),
                           mean_job_s=round(sum(j['duration_s'] for j in done) / n, 1) if n else None,
                           contacts_logged=dict(
                               robot_caused=sum(e['kind'] == 'robot_caused' for e in self.events),
                               robot_robot=sum(e['kind'] == 'robot_robot' for e in self.events),
                               obstacle_hit=sum(e['kind'] == 'obstacle_hit' for e in self.events)),
                           failures=failures, current_round=self.round)
            (out_dir / 'summary.json').write_text(json.dumps(summary, indent=1))

    rclpy.init()
    node = Floor()
    node.spawn_world()
    deadline = time.monotonic() + 60.0
    while len(node.robot) < len(ROBOTS) and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.2)
    if len(node.robot) < len(ROBOTS):
        print(f'ABORT: only {sorted(node.robot)} publish odometry; not starting jobs.', flush=True)
        rclpy.try_shutdown()
        sys.exit(2)
    node.next_round_at = time.monotonic() + 3.0
    node.started = True
    print('World ready: clutter, people and AGVs placed.', flush=True)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        for entry in list(node.people.values()) + list(node.agvs.values()):
            entry['pub'].publish(Twist())
        node._write_summary()
        jobs_file.close()
        trace_file.close()
        node.destroy_node()
        rclpy.try_shutdown()


# --------------------------------------------------------------------------- watch

EVENT_PATTERNS = [
    (re.compile(r'AVOID (robot_\d): (.*?); keep out of (\d+) cells \(giving way to (.*)\)'),
     lambda m: f'DEADLOCK {m[1]} must give way to {m[4]}: {m[2]}'),
    (re.compile(r'(robot_\d): traffic avoid: (.*)'), lambda m: f'GIVE-WAY {m[1]} {m[2]}'),
    (re.compile(r'(robot_\d): resuming route after stepping aside'), lambda m: f'GIVE-WAY {m[1]} resumes its route'),
    (re.compile(r'(robot_\d) yielding to (robot_\d) \(cell (\(.*?\)) at step (\d+), (body|route) of\)'),
     lambda m: f'TRAFFIC  {m[1]} waits for {m[2]} ({"robot standing in its way" if m[5] == "body" else "reserved route"})'),
    (re.compile(r'(robot_\d): dynamic guard stop: yielding pose='), lambda m: f'TRAFFIC  {m[1]} holding (coordinator)'),
    (re.compile(r'(robot_\d): dynamic guard (slow|stop|turn|reverse): (.*?) pose='),
     lambda m: f'GUARD    {m[1]} {m[2].upper()}: {m[3]}'),
    (re.compile(r'(robot_\d): replanned around obstacle seen by LiDAR (.*)'),
     lambda m: f'REPLAN   {m[1]} new route around obstacle seen by LiDAR {m[2]}'),
    (re.compile(r'(robot_\d)\S*: [Bb]locked for ([\d.]+)s; replanned (.*)'),
     lambda m: f'REPLAN   {m[1]} blocked {m[2]} s, replanned {m[3]}'),
    (re.compile(r'Assigned task (\S+) to (robot_\d)'), lambda m: f'FLEET    {m[2]} <- {m[1]}'),
    (re.compile(r'Task (\S+) completed by (robot_\d)'), lambda m: f'FLEET    {m[2]} completed {m[1]}'),
]

STATES = {0: 'IDLE', 1: 'ASSIGNED', 2: 'MOVING', 4: 'CHARGING', 5: 'FAULT'}
COLOURS = ['\033[96m', '\033[93m', '\033[92m', '\033[95m', '\033[94m']
RESET, DIM, RED, YEL, BOLD = '\033[0m', '\033[2m', '\033[91m', '\033[33m', '\033[1m'


class LogFollower:
    """Follows a log file by path, reopening it when it is replaced."""

    def __init__(self, path):
        self.path, self.handle, self.inode = path, None, None

    def lines(self):
        if not self.path:
            return []
        try:
            inode = Path(self.path).resolve().stat().st_ino
        except OSError:
            return []
        if inode != self.inode:
            if self.handle:
                self.handle.close()
            self.handle = open(Path(self.path).resolve(), errors='replace')
            self.handle.seek(0, 2)
            self.inode = inode
        return self.handle.readlines()


def watch(args):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from nav_msgs.msg import Odometry, Path as PathMsg
    from std_msgs.msg import Bool
    from warehouse_interfaces.msg import RobotStatus
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'warehouse_navigation'))
    from warehouse_navigation.grid_map import STATIC_RECTANGLES

    x0, x1, y0, y1, cell_x, cell_y = -7.0, 7.0, -6.0, 6.0, 0.25, 0.5
    cols, rows = int((x1 - x0) / cell_x), int((y1 - y0) / cell_y)

    def to_cell(x, y):
        return int((x - x0) / cell_x), rows - 1 - int((y - y0) / cell_y)

    def inside(x, y, rects):
        return any(a <= x <= b and lo <= y <= hi for a, b, lo, hi in rects)

    base = [[' '] * cols for _ in range(rows)]
    for r in range(rows):
        for c in range(cols):
            x, y = x0 + (c + 0.5) * cell_x, y1 - (r + 0.5) * cell_y
            if inside(x, y, STATIC_RECTANGLES):
                base[r][c] = DIM + '#' + RESET
            elif inside(x, y, [b[:4] for b in CLUTTER.values()]):
                base[r][c] = YEL + 'x' + RESET
    for sx, sy in STATIONS:
        c, r = to_cell(sx, sy)
        if base[r][c] == ' ':
            base[r][c] = DIM + 'o' + RESET

    class Watch(Node):
        def __init__(self):
            super().__init__('floor_demo_watch')
            self.pose, self.speed, self.path, self.permit, self.status = {}, {}, {}, {}, {}
            self.movers = {}
            for robot in ROBOTS:
                self.create_subscription(Odometry, f'/{robot}/odom', lambda m, r=robot: self._odom(r, m),
                                         qos_profile_sensor_data)
                self.create_subscription(PathMsg, f'/{robot}/global_path',
                                         lambda m, r=robot: self.path.__setitem__(
                                             r, [(p.pose.position.x, p.pose.position.y) for p in m.poses]), 10)
                self.create_subscription(Bool, f'/{robot}/traffic_permitted',
                                         lambda m, r=robot: self.permit.__setitem__(r, m.data), 10)
                self.create_subscription(RobotStatus, f'/{robot}/status',
                                         lambda m, r=robot: self.status.__setitem__(r, m), 10)
            for name in list(PEOPLE) + list(AGVS) + ['dyn_obs']:
                self.create_subscription(Odometry, f'/{name}/odom',
                                         lambda m, n=name: self.movers.__setitem__(
                                             n, (m.pose.pose.position.x, m.pose.pose.position.y)),
                                         qos_profile_sensor_data)

        def _odom(self, robot, m):
            p = m.pose.pose
            self.pose[robot] = (p.position.x, p.position.y, yaw_of(p.orientation))
            self.speed[robot] = m.twist.twist.linear.x

    rclpy.init()
    node = Watch()
    events = deque(maxlen=12)
    last_event = {}
    log = LogFollower(args.log)
    print('\033[2J', end='')
    try:
        next_draw = 0.0
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            for line in log.lines():
                for pattern, fmt in EVENT_PATTERNS:
                    m = pattern.search(line)
                    if m:
                        text = fmt(m)
                        if time.monotonic() - last_event.get(text[:44], 0.0) > 4.0:
                            last_event[text[:44]] = time.monotonic()
                            events.append(time.strftime('%H:%M:%S ') + text)
                        break
            if time.monotonic() < next_draw:
                continue
            next_draw = time.monotonic() + 0.5
            grid = [row[:] for row in base]
            for i, robot in enumerate(ROBOTS):
                for x, y in node.path.get(robot, [])[1:]:
                    c, r = to_cell(x, y)
                    if 0 <= r < rows and 0 <= c < cols and (grid[r][c] == ' ' or 'o' in grid[r][c]):
                        grid[r][c] = COLOURS[i] + '·' + RESET
            for name, (x, y) in node.movers.items():
                c, r = to_cell(x, y)
                if 0 <= r < rows and 0 <= c < cols:
                    grid[r][c] = (RED + 'P' if name.startswith(('ped', 'dyn')) else YEL + BOLD + 'A') + RESET
            for i, robot in enumerate(ROBOTS):
                if robot in node.pose:
                    c, r = to_cell(*node.pose[robot][:2])
                    if 0 <= r < rows and 0 <= c < cols:
                        grid[r][c] = COLOURS[i] + BOLD + str(i + 1) + RESET
            summary = {}
            if args.summary:
                try:
                    summary = json.loads(Path(args.summary).read_text())
                except (OSError, ValueError):
                    summary = {}
            out = [f'{BOLD}Warehouse floor - live coordination{RESET}  digits=robots  dots=planned route  '
                   f'P=person  A=other-vendor AGV  x=clutter  o=station  #=racks\033[K']
            if summary:
                rate, lower = summary.get('rate'), summary.get('lower_95_exact') or 0.0
                rate_text = '' if rate is None else f' ({100 * rate:.1f}%, 95% lower bound {100 * lower:.1f}%)'
                out.append(f'{BOLD}Jobs {summary.get("succeeded")}/{summary.get("jobs")} succeeded{rate_text}'
                           f'   round {summary.get("current_round")}   rounds 10/10: '
                           f'{summary.get("rounds_10_of_10")}/{len(summary.get("rounds", []))}{RESET}\033[K')
            out += ['+' + '-' * cols + '+'] + ['|' + ''.join(row) + '|' for row in grid] + ['+' + '-' * cols + '+']
            out.append(f'{"robot":8}{"state":10}{"task":34}{"speed":>6}  traffic\033[K')
            for i, robot in enumerate(ROBOTS):
                st = node.status.get(robot)
                permitted = node.permit.get(robot, True)
                out.append(
                    f'{COLOURS[i]}{robot:8}{RESET}{STATES.get(st.state, st.state) if st else "?":10}'
                    f'{(st.current_task_id if st else "")[:33]:34}{node.speed.get(robot, 0.0):6.2f}  '
                    f'{"go" if permitted else RED + "WAIT" + RESET}\033[K')
            out.append(f'{BOLD}Coordination events{RESET}\033[K')
            out += [e[:cols + 40] + '\033[K' for e in events]
            out += ['\033[K'] * (events.maxlen - len(events))
            print('\n'.join(out), end='\033[J', flush=True)
    except (KeyboardInterrupt, Exception) as error:  # noqa: BLE001 - quiet exit on Ctrl+C / shutdown
        if not isinstance(error, KeyboardInterrupt) and type(error).__name__ != 'ExternalShutdownException':
            raise
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=('run', 'watch'))
    parser.add_argument('--jobs', type=int, default=300, help='stop after this many jobs (run)')
    parser.add_argument('--job-timeout', type=float, default=300.0)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--stagger', type=float, default=8.0, help='s between robots\' first jobs of a round')
    parser.add_argument('--out', default='tools/floor_results/latest')
    parser.add_argument('--log', help='launch log to read coordination events from (watch)')
    parser.add_argument('--summary', help='summary.json written by run (watch)')
    args = parser.parse_args()
    run(args) if args.mode == 'run' else watch(args)
