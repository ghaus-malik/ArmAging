# ArmAging: What Happens to a Learned Robot-Arm Policy as the Arm Wears Out?

A visual RL policy is trained once on a new SO-101 arm and then left in service while the hardware drifts:
servos weaken, joints get stiffer, encoder calibration slips, the control loop picks up latency and the wrist
camera mount shifts. This repo simulates that drift in ManiSkill 3 and measures four things:

1. which kind of wear actually breaks the policy,
2. how fast success falls on 20 randomly aging arms over 8 weeks,
3. whether a cheap 1-minute daily check (no task trials) can warn before the policy fails,
4. what a lab should do about it: recalibrate, fine-tune on a schedule, fine-tune when the check alarms, or
   train one policy that expects wear from the start.

**Everything here is simulation.** The aging model is a set of stand-ins (see [section 2](#2-the-aging-model)),
not measurements from a real worn arm.

<p align="center">
  <img src="docs/media/aging_side_by_side.gif" width="760"/>
  <br/>
  <em>One frozen policy lifting the cube on three simulated arms, 4 episodes each. Left: healthy arm (week 0),
  lifts 4 of 4. Middle: arm 1 at week 8 (weak servos, friction, calibration and camera drift, no lag), lifts 4 of 4
  (0.91 over 256 episodes in the timeline). Right: arm 0 at week 8, the same kinds of wear plus one step of control
  lag, lifts 2 of 4 in this short clip (0.07 over 256 episodes in the timeline, so the clip is a lucky draw). The video policy is a retrained copy of
  seed s1 with the same recipe (1.5 M steps). On 256 episodes it scores 0.98 on a healthy arm and 0.04 with one
  step of lag, matching the s1 numbers below. Full video: <code>docs/media/aging_side_by_side.mp4</code>.</em>
</p>

> **Summary of results (all numbers measured, policy success over 256 to 512 episodes per point).**
> * Three frozen Squint policies (3 seeds) lift the cube in **0.99** of episodes on the new arm.
> * **One step (100 ms) of control lag drops success to 0.04.** A 5° calibration offset on three joints drops it
>   to 0.46 and a 6 mm / 6° wrist camera shift to 0.19. Servo weakening up to 99 % and extra joint friction up
>   to 2 N m cost at most 0.03.
> * On 20 randomly aging arms, mean success falls from **0.99 at week 0 to 0.28 at week 8**. The 14 arms that
>   picked up lag end at 0.04, the other 6 at 0.82.
> * Restoring one factor at week 8: fixing lag adds **+0.39** success, fixing the camera +0.06, and fixing
>   servo strength, friction or calibration adds nothing.
> * The daily check's lag estimate separates failing weeks from working ones with AUC 0.92 (precision 1.00,
>   recall 0.83). Adding the tracking and image signals raises recall to 0.98 and gives 0 to 6 weeks of warning,
>   but most alarms are false (precision 0.44).
> * Responses on 10 arms (mean success over weeks 0 to 8): do nothing 0.631, weekly recalibration 0.646,
>   fine-tune every 2 weeks 0.697, fine-tune when the check alarms 0.689 (20 % fewer fine-tunes), **one
>   aging-robust policy 0.778** (one 10-minute training run, shared by all arms).
> * Fine-tuning restores arms without lag to 0.97 at week 8 but leaves arms with lag at 0.00. The robust policy
>   gets 0.32 on the lag arms and 0.91 on the rest.

---

## Contents

1. [Task and policies](#1-task-and-policies)
2. [The aging model](#2-the-aging-model)
3. [Pipeline](#3-pipeline)
4. [Results](#4-results)
5. [Bugs found during the run](#5-bugs-found-during-the-run)
6. [Limitations](#6-limitations)
7. [Reproducing](#7-reproducing)
8. [Repository structure](#8-repository-structure)

---

## 1. Task and policies

| | |
|---|---|
| Robot and task | SO-101 arm, lift a cube (`SO101LiftCube-v1` from [Squint](https://github.com/aalmuzairee/squint), commit `15e16f2`) |
| Simulator | ManiSkill 3.0.1, SAPIEN 3.0.3, GPU PhysX, 256 parallel envs for evaluation |
| Observation | 16×16 RGB from the wrist camera + 12-D state (6 noisy joint readings, 6 controller targets) |
| Action | 6-D joint target deltas (`pd_joint_target_delta_pos`) at 10 Hz, 50-step episodes |
| Policy | Squint (visual SAC with a distributional critic), trained with Squint's domain randomization |
| Training | 1.5 M environment steps, about 9.5 minutes per seed on one RTX 5000 Ada |
| Seeds | 3 policies (s1, s2, s3), all reach 1.00 in Squint's own evaluation |
| Success | the cube is lifted at the last step of the episode |

Week-0 check (`results/week0_check.json`, 512 episodes): the aged environment at zero aging matches Squint's own
environment within 0.008 for every policy (0.990 to 0.994 against 0.996 to 0.998).

## 2. The aging model

`aging/aged_env.py` registers `SO101LiftCubeAged-v1`, a subclass of Squint's task with five factors:

| Factor | What changes in the simulator | Real-world stand-in for |
|---|---|---|
| `weak` | arm joint stiffness, damping and torque limit × (1 − weak) | servo heating and wear |
| `friction` | extra joint friction on the 5 arm joints (N m) | gear wear, dirt |
| `offset` | encoder reads physical angle + offset on shoulder lift, elbow and wrist flex. The controller and the policy both see the offset reading | calibration slip |
| `lag` | actions are applied `lag` control steps (100 ms each) late | USB / servo bus latency |
| `camera` | wrist camera mount shifted by d mm in x and y and d° in pitch and yaw | loose camera mount |

ManiSkill turns gravity off on robot links by default. It is turned back on here (at every week, week 0
included) so weak servos can actually sag under load.

**Sensitivity sweep.** Each factor alone, at increasing levels, for all three policies. The maximum level used
for the timeline is the smallest tested level where mean success falls below half of level 0, or the top of
the sweep if it never does (rule fixed before the timeline ran): weak 0.99, friction 2.0, offset 5°, lag 1 step,
camera 6.

**Aging paths** (`aging/schedules.py`). Each of 20 arms gets its own seeded 8-week path:

* weak grows as W·(week/8)^p with W from 0.3 to 1.0 × max and p from 1 to 2 (wear speeds up),
* friction grows linearly to between 0 and the max,
* calibration jumps: each week each of the 3 joints slips with probability 0.25 by N(0, max/2), clipped,
* lag appears at a random week from 2 to 12 and stays (so some arms never get it within 8 weeks),
* the camera mount does a random walk with steps of N(0, max/3), clipped.

## 3. Pipeline

`run_all.sh GPU` runs these in order. Every stage saves after each unit of work and resumes where it stopped.

| Script | What it does | Time |
|---|---|---|
| `00_check_week0.py` | aged env at zero aging vs Squint's env | 2 min |
| `01_sensitivity.py`, `01b_max_levels.py` | 28 factor levels × 3 policies × 512 episodes | 20 min |
| `04_train_robust.py` | Squint from scratch, 1.5 M steps, every factor sampled from 0 to its max (per env for weak and friction, per episode for the rest) | 10 min |
| `02_timeline.py` | 20 arms × 9 weeks × 3 policies × 256 episodes, the daily check every week, week-8 attribution | 2 h |
| `03_responses.py` | 5 responses on policy s1 for arms 0 to 9 | 1 h 50 min |
| `05_analyze.py` | figures and `results/summary.md` (runs on a laptop) | seconds |
| `06_video.py` | side-by-side video of one policy on a healthy arm and two week-8 arms | 2 min |

**Daily check** (`aging/common.py: probe`). A scripted routine with no cube trials, about 5 seconds in simulation:

1. a fixed square wave on the 4 arm joints, which gives tracking error (commanded target − encoder reading) and
   lag (the shift that best aligns encoder velocity with the commanded velocity),
2. drive to a fixed home pose and grab one wrist image, compared with the week-0 image.

Domain randomization is off and the seed is fixed so weeks can be compared.

**Responses** (policy s1):

| Response | What happens |
|---|---|
| do nothing | frozen policy |
| weekly recalibration | the encoder offset is reset to zero every week |
| fine-tune every 2 weeks | 100 k steps of Squint training in that week's aged simulator, starting from the current policy (assumes the simulator has been matched to the arm) |
| fine-tune when the check alarms | the same fine-tune, but only in weeks where the check alarms against the check at the last fine-tune: tracking error up 50 %, more lag, or image change above the change from a 2 mm / 2° camera shift |
| one aging-robust policy | the policy from `04_train_robust.py`, never updated |

## 4. Results

All tables are generated into `results/summary.md` by `scripts/05_analyze.py`.

### 4.1 Which kind of wear matters

<p align="center"><img src="docs/fig_sensitivity.png" width="100%"/></p>

| Factor | Levels where mean success stays ≥ 0.95 | First level that hurts |
|---|---|---|
| servo weakening | 0 to 0.97 | 0.99 → 0.966 |
| extra friction | 0 to 2.0 N m (all) | none |
| calibration offset | 0 to 2° | 3° → 0.934, 5° → 0.460, 8° → 0.106 |
| control lag | 0 | 1 step → 0.040, 2 steps → 0.000 |
| camera drift | 0 to 2 | 4 → 0.695, 6 → 0.188, 10 → 0.003 |

The policies are almost immune to slower, weaker joints. A likely reason is that they act through small target
deltas at 10 Hz on a light arm, so even a much softer PD drive gets close to each target (tracking error in the
daily check only rises from 0.0036 to 0.0102 rad at 99 % weakening). They are not immune
to anything that breaks the timing between what they see and what the arm does (lag), or to anything that moves
the picture they were trained on (camera, and the offset, which moves the gripper relative to where the policy
thinks it is).

### 4.2 Twenty arms over eight weeks

<p align="center"><img src="docs/fig_timeline.png" width="80%"/></p>

| Week | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| Mean success (3 policies) | 0.992 | 0.932 | 0.753 | 0.664 | 0.518 | 0.474 | 0.384 | 0.357 | 0.275 |
| Arms with lag | 0 | 0 | 2 | 4 | 7 | 7 | 10 | 11 | 14 |

The three policy seeds age almost identically (week-8 success 0.26, 0.29, 0.27), so the decline belongs to the
arm, not to one unlucky policy.

### 4.3 What broke the policies

<p align="center"><img src="docs/fig_attribution.png" width="75%"/></p>

At week 8 each factor is restored on its own while the rest stay aged (20 arms × 3 policies × 256 episodes).
Restoring lag takes success from 0.275 to 0.667. Restoring the camera takes it to 0.331. Servo strength,
friction and calibration each change it by less than 0.01. Even with lag fixed, the arms are at 0.667 and not
0.99. Restoring any single other factor recovers almost nothing, so the remaining loss probably comes from
several small drifts (mainly camera and calibration) acting together. This run did not test pairs of factors.

### 4.4 Can a daily check warn in time?

Unit: one arm-week (20 arms × weeks 1 to 8 = 160). Failure = mean success of the three policies below 0.5
(66 arm-weeks).

| Check signal | AUC for failure |
|---|---|
| lag estimate | **0.917** |
| tracking error / week-0 tracking error | 0.673 |
| wrist-image change at the home pose | 0.635 |

| Alarm rule | Precision | Recall | Warning before first failing week |
|---|---|---|---|
| any lag | 1.00 | 0.83 | 0 weeks (the alarm and the failure arrive together) |
| any lag, or tracking > 1.5× week 0, or image change > 2 mm / 2° shift | 0.44 | 0.98 | median 3 weeks (0 to 6) over the 16 arms that fail |

The lag estimate never raised a false alarm. The 11 failing weeks it missed are weeks with no lag.
It gives no advance warning, though, because lag arrives in one step and breaks the policy at once. The broad
rule warns weeks ahead, but in this aging model the camera drifts a little every week on every arm, so the image
signal fires on many arms that never fail.

### 4.5 What to do about it

<p align="center"><img src="docs/fig_responses.png" width="80%"/></p>

| Response (policy s1, arms 0 to 9) | Mean success, weeks 0 to 8 | Week-8 success | Fine-tunes per arm | GPU minutes per arm |
|---|---|---|---|---|
| do nothing | 0.631 | 0.304 | 0 | 0 |
| weekly recalibration | 0.646 | 0.291 | 0 | 0 |
| fine-tune every 2 weeks | 0.697 | 0.389 | 4.0 | 4.1 |
| fine-tune when the check alarms | 0.689 | 0.380 | 3.2 | 3.3 |
| one aging-robust policy | **0.778** | **0.556** | 0 | 10.3 once, shared by all arms |

Split by whether the arm has lag at week 8 (6 of these 10 arms do):

| Response | Week 8, arms with lag | Week 8, arms without lag |
|---|---|---|
| do nothing | 0.048 | 0.688 |
| fine-tune every 2 weeks | 0.001 | **0.972** |
| fine-tune when the check alarms | 0.002 | 0.946 |
| one aging-robust policy | **0.320** | 0.910 |

* Fine-tuning fully repairs slow drift (camera, calibration) but 100 k steps in a lagged simulator does not teach
  the policy to cope with lag. On lag arms it ends slightly worse than doing nothing.
* Fine-tuning only on alarms matched the 2-week schedule (0.689 vs 0.697) with 20 % fewer fine-tunes.
* Recalibration barely helps because calibration slip was never the main problem (section 4.3).
* The robust policy pays about 0.02 on the new arm (0.97 at week 0 against 0.99) and is the only response that
  keeps any success on lag arms.

## 5. Bugs found during the run

Four bugs were found and fixed before the final results. All numbers above come from the fixed code.

1. **Success at the last step read 0.000 for every policy.** ManiSkill's vector env resets an episode as soon as
   it ends, so `info["success"]` at step 50 belonged to the new episode. The evaluation now reads
   `info["final_info"]`. The daily check had the same problem (70 steps crossed the 50-step reset), so it now
   starts a fresh episode before the home-pose image.
2. **Servo weakening had no effect at first.** GPU PhysX ignores drive changes made after the scene is built,
   and ManiSkill disables gravity on robot links. Drives are now set at load time and gravity is on.
3. **Fine-tuning did nothing.** Squint saves its checkpoint only when it evaluates, and the fine-tune runs had
   evaluation pushed out to 100 M steps, so the "fine-tuned" checkpoint was the step-0 copy of the old policy.
   The first run of the responses stage therefore showed fine-tuning equal to doing nothing. Fine-tunes now
   evaluate and save at the end, and the script refuses a checkpoint saved before the last step.
4. **The image alarm fired every week.** The week-0 check renders without randomization, so its image noise
   floor is exactly 0 and "4× noise" was always exceeded. The threshold is now the image change caused by a
   2 mm / 2° camera shift (2.97), the largest shift that costs under 5 % success in the sweep.

## 6. Limitations

* **Simulation only.** No real SO-101 was aged. The five factors are simple stand-ins. Real servo wear also
  changes backlash, heating over a session and gear noise, none of which are modelled.
* The finding that weak servos and friction do not matter is partly a property of the simulator: a PD drive at
  1 % stiffness still reaches small targets on a light arm. A real hobby servo near its torque limit may behave
  differently.
* Lag is all-or-nothing here (0 or 1 step, the sweep maximum), which is why it dominates. A 20 to 50 ms lag
  would need a finer control rate to model.
* The camera random walk is applied to every arm every week, which inflates false alarms from the image signal.
* The fine-tune responses assume the simulator has been matched to each worn arm, which is the hard part in
  practice.
* Responses were run on one policy seed (s1) and 10 arms. Each success value has a binomial standard error of
  about 0.03 at 256 episodes.

## 7. Reproducing

```bash
git clone https://github.com/aalmuzairee/squint && cd squint && git checkout 15e16f2
# install ManiSkill 3.0.1, SAPIEN 3.0.3, torch 2.7 (CUDA 12.8), tensordict 0.8.3, torchrl 0.8.1, tyro
for s in 1 2 3; do python train_squint.py --env_id=SO101LiftCube-v1 --seed=$s --exp_name=lift_s$s \
  --num_envs=1024 --total_timesteps=1500000; done
mkdir -p ../ArmAging/checkpoints && for s in 1 2 3; do cp runs/lift_s$s/ckpt.pt ../ArmAging/checkpoints/lift_s$s.pt; done

cd ../ArmAging
export SQUINT_DIR=../squint
bash run_all.sh 0            # GPU index; about 4.5 hours on one RTX 5000 Ada
python scripts/05_analyze.py # figures and results/summary.md
python scripts/06_video.py checkpoints/lift_s1.pt   # docs/media video
```

## 8. Repository structure

```
aging/
  aged_env.py        SO101LiftCubeAged-v1: the five aging factors on top of Squint's task
  common.py          env construction, policy loading, evaluation, the daily check
  schedules.py       random 8-week aging paths, restore-one-factor helper
  train_wrapper.py   runs Squint's trainer on the aged env
scripts/             00 to 06, see section 3
results/
  sensitivity.json, max_levels.json, week0_check.json
  timeline/armNN.json   per week: aging state, daily check, success of 3 policies; week-8 attribution
  responses/armNN.json  per response: weekly success, fine-tunes, GPU minutes
  probe_threshold.json, summary.json, summary.md, log_*.txt
docs/fig_*.png
docs/media/                   video
```
