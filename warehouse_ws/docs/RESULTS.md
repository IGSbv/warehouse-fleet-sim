# Results: five-robot warehouse floor with people, AGVs and clutter

Status: **closed out on 2026-12-09.** The 99 % job-success target was dropped
before it was proven. Only measured numbers appear below.

## Headline (floor measurement attempt 7)

| Item | Value |
|---|---|
| Build | tag `floor-attempt7-299of300` = commit `43ba859` |
| Controller | classical (A* + path follower) + traffic coordinator + dynamic guard |
| Seed | 29 (one seed only) |
| Jobs | 300 (30 rounds of 10) |
| Succeeded | **299** (99.67 %) |
| 95 % lower bound, exact one-sided Clopper-Pearson | **98.4 %** |
| 95 % lower bound, Wilson | 98.5 % |
| Rounds with 10/10 | 29 of 30 |
| Robot-caused contacts | **0** |
| Robot-robot contacts | 0 |
| Contacts where a person or AGV touched a robot that was not driving toward it | 17 (12 `ped_picker`, 1 `ped_loiter`, 2 `agv_north`, 2 `agv_south`) |
| Job time limit | 600 s |
| Job time, successful jobs | median 113 s, 95th percentile 234 s, max 417 s |
| Successful jobs finishing within 300 s | 295 of 299 |

The single failure was job `r007_robot_5_2_232011`, which got no result in 600 s.
It was a standoff between robot_5 and robot_2 at the west-corridor mouth.

The 600 s limit matters. With a 300 s limit, 4 more jobs would have counted as
failures, so the score would have been 295/300.

This result does **not** show 99 % at 95 % confidence. The lower bound is 98.4 %.
With one failure, about 473 jobs on the same build would be needed. That run was
not done.

Evidence is in `tools/floor_results/measure_20261208_231909/`:

- `summary.json`: the summary above
- `jobs.jsonl`: one line per job
- `run.log`: the run's log

It was produced by `python3 tools/floor_demo.py run --jobs 300 --job-timeout 600 --seed 29`.

### Earlier attempts (each on different code)

Each attempt found a failure, which was fixed before the next one. Their results
come from different builds and are **not pooled** with attempt 7.

| Attempt | Seed | Jobs succeeded |
|---|---|---|
| 1 | 7 | 16/17 (stopped) |
| 2 | 11 | 219/221 |
| 3 | 13 | 34/37 |
| 4 | 17 | 20/21 |
| 5 | 19 | 78/79 (stopped) |
| 6 | 23 | 288/300 (all 12 failures came from one robot trapped beside a bin) |
| 7 | 29 | 299/300 |

## World setup (tools/floor_demo.py)

The world is Gazebo Classic 11 on ROS 2 Humble, running in the GUI under WSL2.

- **Fleet:** 5 differential-drive robots, each with 360° LiDAR. The robots
  coordinate through a central time-space reservation coordinator, which
  detects waits-for cycles and standoffs and orders one robot to step aside.
- **Static clutter not in the map:** 6 objects. These are 2 pallets, 2 box
  stacks, a cart and a bin. Robots find them only through LiDAR.
- **People:** 4 scripted walkers, each 0.25 m radius and moving at 0.30–0.50 m/s:
  - `ped_picker` crosses the south aisle.
  - `ped_aisle` loops along an aisle, keeping right.
  - `ped_loiter` stands for 25 s at each end of its route.
  - `ped_corridor` works along the wall side of the east corridor.

  A walker pauses when a robot is close in front of it, sidesteps after 4 s, and
  turns back or waits after 8 s.
- **Other vehicles:** 2 AGVs from "another vendor". They do not talk to the
  fleet. Each shuttles along its own lane and stops when anything is within
  1 m ahead.
- **Jobs:** each job is a pickup followed by a drop-off, drawn at random from
  15 stations. A round has 10 jobs, 2 per robot. Robots' first jobs start 8 s
  apart, and robots park along the south wall between rounds.
- **Success rule:** a job succeeds if the robot reports success within the time
  limit **and** causes no contact while on that job. A robot causes a contact
  by overlapping another robot, or by touching a person, AGV or piece of
  clutter while driving toward it faster than 0.05 m/s.

## Dynamic-obstacle tests (tools/run_dynamic_obstacle_tests.sh): 5 of 6 pass

| Controller | Scenario | Verdict | Tasks | Robot-caused contacts | Run |
|---|---|---|---|---|---|
| classical | crossing | PASS | 1/1 | 0 | 20261208_225205 |
| classical | head-on | PASS | 1/1 | 0 | 20261208_225205 |
| classical | 5-robot fleet | PASS | 5/5 | 0 | 20261208_225205 |
| RL | crossing | PASS | 1/1 | 0 | 20261208_230849 |
| RL | head-on | PASS | 1/1 | 0 | 20261208_230849 |
| RL | 5-robot fleet | **FAIL_TASK** | 4/5 | 0 | 20261208_230849 |

- **Build used for each run.** The classical run used commit `9a3d4a2`. The only
  change between `9a3d4a2` and `43ba859` is one line in the RL node, so the
  classical code tested is the same as the attempt-7 build. The RL run used the
  `43ba859` code, with the 0.45 m/s tracker in effect.
- **Why RL fleet failed.** robot_4 did not finish within the fixed 320 s
  limit. There were no robot-caused contacts.
- **Each run happened once.** These are single runs, not success rates.

## Limits (read before quoting any number)

1. **One seed.** The headline comes from a single 300-job run with seed 29.
   Other seeds and layouts were not measured on this build.
2. **People and AGVs are scripted and cooperative.** The walkers pause and step
   aside for robots. `ped_aisle` keeps right like the robots, and `ped_corridor`
   stays on the wall side. Real people would be less predictable.
3. **The results come from the classical controller plus the traffic
   coordinator,** not from the RL policy. The floor measurement used only the
   classical controller.
4. **In the RL tests, the hand-written route tracker did most of the driving,
   not the policy.** The policy runs only inside its training envelope; the
   tracker drives everywhere else. The RL node logs `STAGE_STATS`, which shows
   how far each part drove. In the RL fleet run, the policy drove 0.4–23.9 m
   per robot and the tracker drove 17–39 m. In the head-on run, the tracker did
   all of the driving. **The RL policy needs retraining in Isaac Sim / Isaac Lab**
   before any RL result can be credited to it. Retraining would need:
   - long routes with corners and goals beside racks
   - goals approached from any direction
   - a reward for making progress at speed
   - moving peers and pedestrians in training
   - re-certification of the safety shield envelope afterwards

   The certified shield and ONNX model were left unchanged.
5. **Two later fixes are unvalidated.** Commit `ad6bc2b` targets attempt 7's one
   failure: it swaps which robot gives way after repeated orders, and it stops
   step-aside routes from passing other robots. It has passed the 32 navigation
   unit tests only. No floor run or dynamic test suite has been run on it, and
   the 299/300 result does not apply to it.
