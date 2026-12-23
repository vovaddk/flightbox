# flightbox

[![CI](https://github.com/vovaddk/flightbox/actions/workflows/ci.yml/badge.svg)](https://github.com/vovaddk/flightbox/actions/workflows/ci.yml)

**Post-flight diagnostics for unmanned aircraft. Reads an ArduPilot or PX4 flight log and tells the maintenance crew what went wrong, or is about to.**

flightbox turns a log into a short list of findings. Each one has a severity, the time range,
the measured values next to the limit they were compared with, the source of that limit, and
what to inspect on the aircraft. Results of many flights go into a small database that shows
how an airframe or a battery changes over time.

It is a tool for flight safety and maintenance. It has no mission planning, targeting, payload
or autonomy features, and it drops absolute coordinates while reading a log.

Python 3.12+ · NumPy · Pydantic · Jinja · SQLite · uv · ruff · pyright (strict) · pytest · Hypothesis

> **All flights in this repository are synthetic.** They come from the generator in
> `src/flightbox/synth`, start at 0° N 0° E in the open ocean, and contain faults of known
> size. Only eight real logs were tried so far, none with a confirmed fault. See [Limits](#limits).

![Findings of a flight report](docs/report-desktop.png)

![Timeline and synchronized charts](docs/charts-desktop.png)

| Phone | Phone, charts | Fleet history |
| --- | --- | --- |
| ![Report on a phone](docs/report-phone.png) | ![Charts on a phone](docs/charts-phone.png) | ![Fleet history on a phone](docs/fleet-phone.png) |

The page also has a [dark theme](docs/charts-dark.png). All pictures come from
`node scripts/screenshots.mjs demo docs`, which also fails if a page logs an error or is wider
than the screen.

## Try it

You need [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/vovaddk/flightbox.git
cd flightbox
uv sync
uv run flightbox demo demo
```

This writes two synthetic logs with faults, their reports and a fleet history into `demo/`.
Open `demo/demo-many-faults.html` and `demo/fleet.html` in a browser.

With your own log:

```sh
uv run flightbox analyze flight.bin --html report.html --json report.json
uv run flightbox analyze flight.ulg --json - --fail-on critical

uv run flightbox fleet add flight.ulg --airframe QUAD-1 --battery PACK-A
uv run flightbox fleet show
uv run flightbox fleet report --html fleet.html
```

ArduPilot logs do not contain the number of battery cells. flightbox works it out from the voltage
at the start when that is clear, and otherwise asks for `--cells 6`.

Exit codes: 0 done, 1 a finding at the level of `--fail-on`, 2 the input cannot be used.

## What it checks

| Check | Reports | Limits (warning / critical) | Source of the limits |
| --- | --- | --- | --- |
| `vibration.level` | Vibration of an IMU | 30 / 60 m/s² (ArduPilot), 4.9 / 9.8 m/s² (PX4) for 3 s | ArduPilot docs, PX4 Flight Review |
| `vibration.clipping` | Accelerometer at the end of its range | 100 events / in 5 or more separate 10 s windows | ArduPilot docs / estimate |
| `battery.low_voltage` | Cell voltage under load | 3.5 / 3.3 V for 3 s | PX4 docs, ArduPilot docs |
| `battery.resistance` | Estimated resistance per cell | 10 / 20 mΩ | estimate |
| `motors.imbalance` | One motor works harder in hover | 15 / 30 % from the median | estimate |
| `motors.saturation` | A motor at its maximum | 1 s / 5 s in total | ArduPilot source / estimate |
| `compass.heading` | Compass against yaw from GNSS | 20 / 45° for 5 s | estimate |
| `compass.interference` | Field strength changes with throttle | 30 / 60 % | ArduPilot docs |
| `gnss.degraded` | Poor geometry, few satellites, lost fix | HDOP 2, or 1.5 with fewer than 12 satellites / no 3D fix for 1 s | ArduPilot docs / estimate |
| `gnss.interference` | Jamming indicator, receiver alarm, position jump | indicator 80 / jump of 10 m | PX4 docs / estimate |
| `ekf.innovation` | Sensors that the EKF does not believe | one ratio above 1 / the EKF failsafe condition (two above 0.8) for 1 s | ArduPilot docs and source |
| `failsafe.event` | Failsafes in flight | radio, ground station and similar / battery, EKF, crash, thrust loss and similar | own grouping |
| `failsafe.log_end` | Log that ends in the air | always critical | |

Every number is in [`thresholds.toml`](src/flightbox/thresholds.toml) with its source, or is
marked there as an own estimate with the reason. The report shows the same next to each value.
`--thresholds my.toml` changes single values, for example 2.7 V per cell for a Li-ion pack.

A check that cannot run says why, for example "vibration samples for only 25% of the flight". It
needs data for most of the flight before it may count as passed.

A few decisions that are easy to get wrong:

- **Compass against GNSS.** Ground course is not heading, because a multirotor can fly
  sideways. flightbox compares the compass with the yaw that the EKF of both autopilots derives
  from IMU and GNSS velocity alone. That estimate never sees the compass. It is only used where
  its own uncertainty is small enough.
- **Battery resistance.** Voltage falls because of the load and because the pack gets empty.
  Subtracting a 10 s moving mean from voltage and current leaves only the quick changes, and
  their ratio is the ohmic resistance of cells, plugs and wires.
- **Vibration.** The two autopilots filter vibration differently, so their numbers cannot be
  compared and each has its own limits. PX4 before 1.13 logged another unit and is not judged.
- **Interference** is only ever "suspected". A log cannot tell a jammer from a USB 3 cable next
  to the antenna, and the advice starts with the aircraft itself.

## How well the rules work

Synthetic data: 456 simulated flights, 120 of them healthy. In brackets: 95 % confidence interval.

| Check | Precision | Recall | TP | FP | FN |
| --- | --- | --- | --- | --- | --- |
| `vibration.level` | 87% (68 to 95) | 83% (64 to 93) | 20 | 3 | 4 |
| `vibration.clipping` | 100% (86 to 100) | 96% (80 to 99) | 23 | 0 | 1 |
| `battery.low_voltage` | 100% (85 to 100) | 88% (69 to 96) | 21 | 0 | 3 |
| `battery.resistance` | 100% (86 to 100) | 96% (80 to 99) | 23 | 0 | 1 |
| `motors.imbalance` | 100% (85 to 100) | 88% (69 to 96) | 21 | 0 | 3 |
| `motors.saturation` | 100% (86 to 100) | 100% (86 to 100) | 24 | 0 | 0 |
| `compass.heading` | 92% (75 to 98) | 96% (80 to 99) | 23 | 2 | 1 |
| `compass.interference` | 100% (82 to 100) | 71% (51 to 85) | 17 | 0 | 7 |
| `gnss.degraded` | 100% (83 to 100) | 79% (60 to 91) | 19 | 0 | 5 |
| `gnss.interference` | 100% (92 to 100) | 96% (86 to 99) | 46 | 0 | 2 |
| `ekf.innovation` | 100% (85 to 100) | 92% (74 to 98) | 22 | 0 | 2 |
| `failsafe.event` | 100% (86 to 100) | 100% (86 to 100) | 24 | 0 | 0 |
| `failsafe.log_end` | 100% (86 to 100) | 100% (86 to 100) | 24 | 0 | 0 |

Healthy flights with any finding: 0 of 120.

Recall by size of the injected fault, each range split into three equal parts:

| Fault | Range | Small | Medium | Large |
| --- | --- | --- | --- | --- |
| `prop_damage` | 1.5 to 8 times normal vibration | 4/8 | 8/8 | 8/8 |
| `loose_mount` | 20 to 400 clips per minute | 11/12 | 7/7 | 5/5 |
| `aged_battery` | 8 to 30 mOhm per cell | 7/8 | 10/10 | 6/6 |
| `overdischarge` | 0.86 to 1 share of capacity used | 11/11 | 7/8 | 3/5 |
| `weak_motor` | 0.08 to 0.5 extra command | 5/8 | 9/9 | 7/7 |
| `thrust_limit` | 0.5 to 12 seconds at the limit | 8/8 | 8/8 | 8/8 |
| `compass_power_wire` | 0.15 to 1 field change at hover | 0/7 | 9/9 | 8/8 |
| `compass_moved` | 10 to 90 degrees | 9/10 | 9/9 | 5/5 |
| `gnss_masking` | 4 to 16 satellites lost | 4/9 | 7/7 | 8/8 |
| `gnss_jamming` | 60 to 220 jamming indicator | 8/8 | 4/4 | 12/12 |
| `gnss_jump` | 5 to 80 metres | 8/10 | 8/8 | 6/6 |
| `ekf_divergence` | 0.6 to 2.5 peak test ratio | 6/8 | 9/9 | 7/7 |
| `radio_loss` | 1 to 20 seconds | 8/8 | 8/8 | 8/8 |
| `power_loss` | 0.4 to 0.9 share of the flight | 9/9 | 9/9 | 6/6 |

Reproduce it with the command below. It takes about half a minute on 8 cores.

```sh
uv run flightbox evaluate --output docs/metrics.md
```

How to read this:

- The flights are **simulated by the same project that wrote the rules**. The numbers show that
  the rules do what they claim on this model, at which fault size they start to see something,
  and that harmless oddities (wind, hard landing, cold battery, few satellites and others) do
  not set them off. They do **not** predict precision or recall on real aircraft.
- Some faults are injected as the very number that a rule compares with its limit: the EKF
  ratios, the jamming indicator and the uncertainty of the GNSS yaw. Those rows test the timing
  and the plumbing, not the physics. The PX4 vibration metric is a scaled copy of the ArduPilot
  one, so it is not independent evidence either.
- Every simulated aircraft is a quadcopter with one battery, one compass and one flight per log.
  Dead sensors, holes in a log, tricopters and second batteries are covered by unit tests only.
- Fault sizes are drawn from a range that starts below the limits, so a recall under 100 % is
  intended. The second table shows where each rule becomes reliable.
- All five false positives are in flights with another fault. Three are vibration warnings while
  the motors ran at full power, two are a compass that was already slightly off.
- Three of the five largest `overdischarge` cases were found. ArduPilot flights that take off with
  a half-empty pack leave the cell count open, so the voltage check is skipped until `--cells` is
  given. A wrong guess would hide the drained pack.
- PX4 topics are written at the rates seen in real logs, some only once per second.
- The logs are written as real `.bin` and `.ulg` files by writers that do not share code with
  the parsers, so the readers are part of the test.
- While developing the rules only seeds below 100000 were used. The evaluation starts there. One
  independent code review did look at some of these flights. It led to general fixes, such as
  handling topics logged once per second, and no limit was tuned to them. Other seeds are still
  the same simulator, not an independent test set.
- A side effect that is physically right, such as the EKF reacting to a position jump, counts
  neither for nor against a rule. The list is in [`faults.py`](src/flightbox/synth/faults.py).

### Tried on real logs

Eight public logs were read once: an ArduCopter flight, two short samples from the test files of
pymavlink and pyulog, an old PX4 sample, and four quadcopter flights with PX4 1.14 to 1.16 from
[PX4 Flight Review](https://review.px4.io) (CC-BY PX4). The files are not in this repository,
because they contain real positions.

What fitted: units and axes. On the four flights with enough data, 95 % of the compass headings
were within 2 to 8° of the yaw from GNSS. The ArduCopter flight had no findings.

What was wrong and is fixed now, each with a test:

- The log said 1 cell for a 24 V pack, so the voltage limits meant nothing. A cell count that does
  not fit the voltage is now ignored.
- A hole in the whole log was reported as a dead GNSS receiver.
- PX4 logs start at arming and hold only about ten compass samples before takeoff. The
  interference check wanted 20 and never ran.

Findings that look right but that nobody has confirmed: one aircraft whose motors 1 and 2 worked
twice as hard as 3 and 4, and one with strong vibration on all three IMUs. Eight logs without known
faults say nothing about recall.

## How it is built

```mermaid
flowchart LR
  BIN["ArduPilot .bin"] --> RA["readers/ardupilot.py<br/>pymavlink"]
  ULG["PX4 .ulg"] --> G["ulog_guard.py<br/>structure and limits"] --> RP["readers/px4.py<br/>pyulog"]
  RA & RP --> M["model.py<br/>FlightLog: SI units, one clock"]
  M --> R["rules/<br/>7 modules, 13 checks"]
  T["thresholds.toml"] --> R
  R --> H["HTML report"] & J["JSON"] & F[("SQLite<br/>fleet history")]
  F --> FH["fleet page<br/>trends"]
  S["synth/<br/>simulated flights"] -.-> BIN & ULG
```

- **One typed model.** Units, axes and the time base are converted once, in the readers. Rules
  never see a raw log, so each rule is a plain function that can be tested with a few arrays.
- **Fleet trends** use the Theil-Sen slope and a Mann-Kendall test, which compare pairs of
  flights, so one flight on a cold morning does not make a trend. A trend needs at least six
  flights and p < 0.01.
- **The report** is one HTML file without external requests. The charts are about 500 lines of
  plain JavaScript that share one cursor and one zoom. Every chart has a table with its values
  and works with the keyboard.

### Logs are untrusted input

- A truncated or corrupt log gives one clear sentence with the position of the damage and exit
  code 2. `--allow-damaged` reads what is left and marks the report as incomplete, because a log
  cut off by a crash is often the interesting one.
- Property-based tests truncate logs, overwrite bytes, remove and repeat blocks. Whatever comes
  out must be a valid result or that one kind of error. They found a crash on logs without flight
  modes, a leaked file handle and a wrong clock when one of two timestamps is corrupt.
- A ULog file of a few hundred bytes can declare nested types that expand to billions of fields.
  The limit sits inside the parser, where the fields are made, so no odd spelling gets past it. A
  DataFlash message with a declared length of 0 would keep the parser in place forever and is
  rejected too.
- Files over 512 MiB are refused. Reading takes about eight times the size of the file in memory.
- Text from a log is escaped in the report. A content security policy with hashes blocks any
  other script and every network request as a second line.

## Limits

- **No real log with a known fault has been tried.** The synthetic logs are written by this project
  too, so a wrong assumption about a fault could be in both places.
- Findings are hints for an inspection. They are not an airworthiness approval, and a report
  without findings does not prove that an aircraft is safe.
- Many limits are my own estimates, above all motor imbalance, battery resistance and compass
  heading. They need tuning on a real fleet.
- The rules are written for multirotors. For other vehicles the motor checks are skipped. Coaxial
  frames can exceed the imbalance limit by design.
- An own `FS_EKF_THRESH` on the aircraft is not taken over, the EKF rule uses the default 0.8.
- The cell count is only guessed for usual packs. For 7S, 14S or 18S use `--cells`.
- Voltage limits are for LiPo cells. Resistance includes plugs and wires, and it is higher in a
  cold pack, so the trend of one pack says more than a single value.
- The PX4 reader follows the message definitions of released versions. The development branch
  renames some GNSS topics, and those logs would show the GNSS checks as skipped.
- PX4 logs with a high-rate profile draw motor outputs as dense bands. Zoom in to tell them apart.
- DataFlash `.log` text files are not supported.

## Licences

flightbox is MIT. The core and the PX4 reader only need packages under permissive licences
(NumPy, Pydantic, Jinja, and pyulog under BSD-3-Clause).

Reading ArduPilot logs needs [pymavlink](https://github.com/ArduPilot/pymavlink). Its package
says LGPLv3, but the header of the module that reads DataFlash says GPLv3 or later. It is
therefore an optional extra, `flightbox[ardupilot]`, that flightbox neither contains nor
installs by default. Someone who distributes a program that bundles both has to follow the terms
of the GPL. (`uv sync` in this repository does install it, for the tests.)

## Development

```sh
uv run ruff check . && uv run ruff format --check .
uv run pyright
node --check src/flightbox/report/report.js
uv run pytest -n auto
FUZZ_EXAMPLES=500 uv run pytest -n auto tests/test_properties.py
```

CI runs the same checks on Linux with Python 3.12 and 3.13, and on Windows.
