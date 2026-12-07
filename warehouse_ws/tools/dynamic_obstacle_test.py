#!/usr/bin/env python3
"""Dynamic-obstacle collision test for the warehouse AMR Gazebo simulation.

A blind, person-sized cylinder ("dyn_obs", spawned with Gazebo's planar-move
plugin) walks through the robots' routes while the fleet manager runs real
delivery tasks. Exact footprint clearance is measured at 50 Hz from odometry.

Contact classes
  robot_caused : robot was driving (>0.05 m/s) toward the obstacle at contact
  obstacle_hit : the blind obstacle walked into a stopped or retreating robot
  robot_robot  : two fleet robots' footprints overlapped

Verdict
  PASS            no robot_caused / robot_robot contact and every task succeeded
  FAIL_COLLISION  at least one robot_caused or robot_robot contact
  FAIL_TASK       no robot-caused contact, but a task failed or timed out
"""
import argparse
import json
import math
import time
from pathlib import Path

ROBOT_HALF = (0.29, 0.23)   # chassis 0.58 m long; wheels make it 0.46 m wide
OBSTACLE_RADIUS = 0.25
MOVING_SPEED = 0.05
CONTACT_CLEAR = 0.02        # hysteresis before a contact counts as ended

SCENARIOS = {
    # Pedestrian sweeps across the bottom aisle while one robot drives through.
    'crossing': dict(robots=1, timeout=150.0, speed=0.5, trigger=None,
                     path=[(0.0, -5.3), (0.0, -3.2)],
                     tasks=[((4.0, -3.65), (4.0, -4.5))]),
    # Pedestrian walks head-on down the rack aisle, 0.3 m off the lane centre.
    'headon': dict(robots=1, timeout=220.0, speed=0.35, trigger='aisle',
                   path=[(4.0, -1.05), (-4.8, -1.05)],
                   tasks=[((4.5, -1.35), (4.5, -4.5))]),
    # Five robots with crossing deliveries plus the pedestrian.
    'fleet': dict(robots=5, timeout=320.0, speed=0.4, trigger=None,
                  path=[(0.0, -5.3), (0.0, -3.2)],
                  tasks=[((4.0, 4.5), (-4.0, -3.65)), ((3.0, 4.5), (-3.0, -3.65)),
                         ((2.0, 4.5), (1.5, -3.65)), ((1.0, 4.5), (2.5, -3.65)),
                         ((0.0, 4.5), (3.5, -3.65))]),
}


# ---------------------------------------------------------------- geometry
def _local(px, py, pose):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = px - x, py - y
    return c * dx + s * dy, -s * dx + c * dy


def point_rect_gap(px, py, pose, half=ROBOT_HALF):
    """Signed distance from a point to a robot footprint (negative = inside)."""
    lx, ly = _local(px, py, pose)
    ox, oy = abs(lx) - half[0], abs(ly) - half[1]
    if ox <= 0.0 and oy <= 0.0:
        return max(ox, oy)
    return math.hypot(max(ox, 0.0), max(oy, 0.0))


def circle_rect_gap(cx, cy, pose, radius=OBSTACLE_RADIUS):
    return point_rect_gap(cx, cy, pose) - radius


def _corners(pose, half=ROBOT_HALF):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + c * a - s * b, y + s * a + c * b)
            for a, b in ((half[0], half[1]), (half[0], -half[1]),
                         (-half[0], -half[1]), (-half[0], half[1]))]


def rect_rect_gap(p, q):
    """Exact gap between two robot footprints (negative = penetration depth)."""
    ca, cb = _corners(p), _corners(q)
    axes = []
    for yaw in (p[2], q[2]):
        axes += [(math.cos(yaw), math.sin(yaw)), (-math.sin(yaw), math.cos(yaw))]
    min_overlap = float('inf')
    for ax, ay in axes:
        pa = [ax * x + ay * y for x, y in ca]
        pb = [ax * x + ay * y for x, y in cb]
        overlap = min(max(pa), max(pb)) - max(min(pa), min(pb))
        if overlap <= 0.0:
            break
        min_overlap = min(min_overlap, overlap)
    else:
        return -min_overlap
    return min([point_rect_gap(x, y, q) for x, y in ca] +
               [point_rect_gap(x, y, p) for x, y in cb])


def moving_toward(pose, speed, tx, ty):
    if abs(speed) <= MOVING_SPEED:
        return False
    hx, hy = math.cos(pose[2]) * speed, math.sin(pose[2]) * speed
    return hx * (tx - pose[0]) + hy * (ty - pose[1]) > 0.0


# ---------------------------------------------------------------- summary
def summarize(directory):
    rows = []
    for path in sorted(Path(directory).glob('*.json')):
        try:
            rows.append(json.loads(path.read_text()))
        except ValueError:
            pass
    head = f"{'controller':<10} {'scenario':<9} {'verdict':<15} {'tasks':<6} " \
           f"{'min gap obs':>11} {'min gap bots':>12} {'robot hit':>9} {'obs hit':>7} {'bot-bot':>7}"
    lines = [head, '-' * len(head)]
    for r in rows:
        c = r.get('contacts', {})
        def fmt(v):
            return '   n/a' if v is None else f'{v:+.3f} m'
        lines.append(
            f"{r.get('controller', '?'):<10} {r.get('scenario', '?'):<9} {r.get('verdict', '?'):<15} "
            f"{r.get('tasks_succeeded', 0)}/{r.get('tasks_total', 0):<4} "
            f"{fmt(r.get('min_gap_robot_obstacle')):>11} {fmt(r.get('min_gap_robot_robot')):>12} "
            f"{c.get('robot_caused', 0):>9} {c.get('obstacle_hit', 0):>7} {c.get('robot_robot', 0):>7}")
    return '\n'.join(lines)


# ---------------------------------------------------------------- ROS node
def run(scenario_name, controller, out_path):
    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from warehouse_interfaces.msg import Task, TaskResult
    from warehouse_interfaces.srv import AssignTask

    sc = SCENARIOS[scenario_name]
    names = [f'robot_{i}' for i in range(1, sc['robots'] + 1)]

    def yaw_of(q):
        return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

    class Tester(Node):
        def __init__(self):
            super().__init__('dynamic_obstacle_tester')
            self.pose, self.speed = {}, {}
            self.obs = None
            self.results = {}
            self.events, self.open_contacts = [], {}
            self.min_obs, self.min_bots = None, None
            self.target = 1
            self.started = sc['trigger'] is None
            self.t0 = time.monotonic()
            self.cmd = self.create_publisher(Twist, '/dyn_obs/cmd_vel', 10)
            self.create_subscription(Odometry, '/dyn_obs/odom', self._obs_odom, qos_profile_sensor_data)
            for n in names:
                self.create_subscription(Odometry, f'/{n}/odom', lambda m, n=n: self._odom(n, m),
                                         qos_profile_sensor_data)
                self.create_subscription(TaskResult, f'/{n}/task_result', self._result, 10)
            self.client = self.create_client(AssignTask, '/fleet/assign_task')
            self.task_ids = []
            self.assignments = {}
            self.trajectory = []
            self._next_sample = 0.0
            self.create_timer(0.02, self._tick)

        def _odom(self, n, m):
            p = m.pose.pose
            self.pose[n] = (p.position.x, p.position.y, yaw_of(p.orientation))
            self.speed[n] = m.twist.twist.linear.x

        def _obs_odom(self, m):
            p = m.pose.pose
            self.obs = (p.position.x, p.position.y, yaw_of(p.orientation))

        def _result(self, m):
            if m.task_id in self.task_ids and m.task_id not in self.results:
                self.results[m.task_id] = dict(robot=m.robot_id, outcome=int(m.outcome), message=m.message,
                                               t=round(time.monotonic() - self.t0, 2))

        def assign(self):
            if not self.client.wait_for_service(timeout_sec=30.0):
                raise RuntimeError('/fleet/assign_task unavailable')
            for i, ((px, py), (dx, dy)) in enumerate(sc['tasks']):
                robot = names[i]
                task = Task()
                task.task_id = f'dyn_{scenario_name}_{i + 1}'
                for pose, (x, y) in ((task.pickup_pose, (px, py)), (task.dropoff_pose, (dx, dy))):
                    pose.header.frame_id = f'{robot}/odom'
                    pose.pose.position.x, pose.pose.position.y = float(x), float(y)
                    pose.pose.orientation.w = 1.0
                task.priority = 100
                req = AssignTask.Request(task=task, robot_id=robot)
                fut = self.client.call_async(req)
                rclpy.spin_until_future_complete(self, fut, timeout_sec=15.0)
                res = fut.result()
                ok = bool(res and res.accepted)
                self.assignments[task.task_id] = dict(robot=robot, accepted=ok,
                                                      message=(res.message if res else 'no response'))
                if ok:
                    self.task_ids.append(task.task_id)
                else:
                    self.results[task.task_id] = dict(robot=robot, outcome=1, message='assignment rejected', t=0.0)
            self.t0 = time.monotonic()

        def _drive_obstacle(self):
            cmd = Twist()
            if self.obs is not None and not self.started and sc['trigger'] == 'aisle':
                self.started = any(p[1] > -2.0 for p in self.pose.values())
            if self.obs is not None and self.started:
                tx, ty = sc['path'][self.target]
                ex, ey = tx - self.obs[0], ty - self.obs[1]
                dist = math.hypot(ex, ey)
                if dist < 0.05:
                    self.target = 1 - self.target
                else:
                    vx, vy = sc['speed'] * ex / dist, sc['speed'] * ey / dist
                    c, s = math.cos(self.obs[2]), math.sin(self.obs[2])
                    cmd.linear.x, cmd.linear.y = c * vx + s * vy, -s * vx + c * vy
                    cmd.angular.z = -2.0 * self.obs[2]
            self.cmd.publish(cmd)

        def _contact(self, key, gap, kind, info):
            now = round(time.monotonic() - self.t0, 2)
            if gap < 0.0 and key not in self.open_contacts:
                self.open_contacts[key] = True
                self.events.append(dict(t=now, pair=key, kind=kind, penetration=round(-gap, 3), **info))
                if kind != 'robot_robot':
                    self.target = 1 - self.target   # blind pedestrian backs off after a bump
            elif gap > CONTACT_CLEAR and key in self.open_contacts:
                del self.open_contacts[key]

        def _sample(self):
            # Diagnostics only (2 Hz): where every body was, for post-mortems.
            now = time.monotonic() - self.t0
            if now < self._next_sample:
                return
            self._next_sample = now + 0.5
            self.trajectory.append(dict(
                t=round(now, 2),
                obs=None if self.obs is None else [round(c, 2) for c in self.obs[:2]],
                robots={n: [round(p[0], 2), round(p[1], 2), round(p[2], 2),
                            round(self.speed.get(n, 0.0), 2)] for n, p in sorted(self.pose.items())}))

        def _tick(self):
            self._drive_obstacle()
            if self.task_ids:
                self._sample()
            if self.obs is not None:
                for n, p in self.pose.items():
                    g = circle_rect_gap(self.obs[0], self.obs[1], p)
                    self.min_obs = g if self.min_obs is None else min(self.min_obs, g)
                    v = self.speed.get(n, 0.0)
                    kind = 'robot_caused' if moving_toward(p, v, self.obs[0], self.obs[1]) else 'obstacle_hit'
                    self._contact(f'{n}-dyn_obs', g, kind, dict(robot_speed=round(v, 3),
                                  robot=[round(c, 2) for c in p], obstacle=[round(c, 2) for c in self.obs[:2]]))
            items = sorted(self.pose.items())
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    (na, pa), (nb, pb) = items[i], items[j]
                    g = rect_rect_gap(pa, pb)
                    self.min_bots = g if self.min_bots is None else min(self.min_bots, g)
                    self._contact(f'{na}-{nb}', g, 'robot_robot',
                                  dict(speeds=[round(self.speed.get(na, 0), 3), round(self.speed.get(nb, 0), 3)]))

    rclpy.init()
    node = Tester()
    deadline = time.monotonic() + 30.0
    while (node.obs is None or len(node.pose) < len(names)) and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    missing = [n for n in names if n not in node.pose] + ([] if node.obs is not None else ['dyn_obs'])
    if missing:
        summary = dict(scenario=scenario_name, controller=controller, verdict='SETUP_FAILED',
                       error=f'no odometry from {missing}')
    else:
        node.assign()
        end = time.monotonic() + sc['timeout']
        done_at = None
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.02)
            if done_at is None and len(node.results) >= len(sc['tasks']):
                done_at = time.monotonic()
            if done_at is not None and time.monotonic() - done_at > 3.0:
                break
        node.cmd.publish(Twist())
        counts = {k: sum(e['kind'] == k for e in node.events) for k in ('robot_caused', 'obstacle_hit', 'robot_robot')}
        succeeded = sum(r['outcome'] == 0 for r in node.results.values())
        if counts['robot_caused'] or counts['robot_robot']:
            verdict = 'FAIL_COLLISION'
        elif succeeded < len(sc['tasks']):
            verdict = 'FAIL_TASK'
        else:
            verdict = 'PASS'
        summary = dict(scenario=scenario_name, controller=controller, verdict=verdict,
                       tasks_total=len(sc['tasks']), tasks_succeeded=succeeded,
                       task_results=node.results, assignments=node.assignments,
                       duration_s=round(time.monotonic() - node.t0, 1),
                       min_gap_robot_obstacle=None if node.min_obs is None else round(node.min_obs, 3),
                       min_gap_robot_robot=None if node.min_bots is None else round(node.min_bots, 3),
                       contacts=counts, events=node.events[:50],
                       trajectory=node.trajectory,
                       obstacle=dict(radius=OBSTACLE_RADIUS, speed=sc['speed'], path=sc['path']),
                       footprint_half_extents=ROBOT_HALF)
    Path(out_path).write_text(json.dumps(summary, indent=1))
    print(f"{controller}/{scenario_name}: {summary['verdict']}  "
          f"tasks {summary.get('tasks_succeeded', 0)}/{summary.get('tasks_total', len(sc['tasks']))}  "
          f"contacts {summary.get('contacts')}  min gap {summary.get('min_gap_robot_obstacle')}")
    node.destroy_node()
    rclpy.shutdown()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scenario', choices=sorted(SCENARIOS))
    ap.add_argument('--controller', default='unknown')
    ap.add_argument('--out', default='dynamic_result.json')
    ap.add_argument('--print-start', metavar='SCENARIO', help='print the obstacle spawn x y and exit')
    ap.add_argument('--summarize', metavar='DIR', help='print a table of result JSON files and exit')
    a = ap.parse_args()
    if a.print_start:
        x, y = SCENARIOS[a.print_start]['path'][0]
        print(x, y)
    elif a.summarize:
        print(summarize(a.summarize))
    elif a.scenario:
        run(a.scenario, a.controller, a.out)
    else:
        ap.error('give --scenario, --print-start or --summarize')


if __name__ == '__main__':
    main()
