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
