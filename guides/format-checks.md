# Built-in episode format checks

Pyramid audits the single-episode v3-style layout written by [storage.py](../pyramid/storage.py). The [inspector](../pyramid/contract.py) reads the serialized tables and their declarations. It runs by default during conversion for robot, simulation and UMI episodes. A pure Ego recording goes through its own [video-only profile](../pyramid/checks.py). This avoids imposing a robot state or action requirement on a camera.

## Inspect one unit

Run the [CPU demo](quickstart.md), then run these commands in the same environment. Both commands are read-only.

```bash
unit=$(find demo-output/runs -type f -name contract.json -print -quit)
test -n "$unit"
python -m pyramid contract --unit "$(dirname "$unit")"
python -m pyramid check --unit "$(dirname "$unit")"
```

The first command prints the format report. The second includes source-specific checks such as motion jumps. The demo has one movement anomaly. A unit may therefore pass the format check and still return a nonzero exit status from the full check. In the web interface, open a motion episode and expand **各组结果**. Download **格式报告** for the diagnostic codes.

| Report group | What the inspector checks |
| --- | --- |
| `structure` | Expected files, shard layout and checksums |
| `info_json` | Version, profile, clock, split, path templates and action availability |
| `data_parquet` | Frame count, index continuity, finite values, types, widths, axis names and binary masks |
| `stats_json` | Counts, extrema, means, population standard deviations and five percentiles recomputed from disk |
| `tasks_parquet` | Single task row, text type and index |
| `episodes_parquet` | Single episode, length and shard pointers |
| `task_refs` | Agreement of episode task text, task IDs and frame references |
| `cameras` | Camera keys, channel order, declared resolution and rate |
| `urdf` | Joint vector widths and declared joint names. Optional local `meta/robot.urdf` is checked for link and joint references |
| `videos` | Exact file set, stream headers, codec, dimensions and available length and rate metadata |
| `coverage` | Half-open row coverage, camera offsets and the last frame interval |

The report records the first finding in each failing group. A checksum mismatch can also trigger a more specific group. A missing optional URDF is recorded as `absent`. The inspector does not load meshes, calibrate a robot, or certify reachability. Full decoding, time drift and kinematic tests are separate. The importer can quarantine unreadable data before a unit is published. Use `contract` on the affected unit directory for structural diagnostics.

## Historical comparison

The original study used a separately installed compliance package. Pyramid implements these eleven groups independently for its own writer. No external QA code or plugin is needed for normal runs. When explicitly supplied, `--qa-dir` loads an additional trusted Python installation. Its result is stored in `external-contract.json`. Either inspector can hold a unit out of the accepted set.

We compared the new decisions against saved independent reports for all 1,139 motion episodes in the six-source study. Both inspectors passed all 1,139 on format. The two video-only episodes took the separate path. We also ran the full source checks on all 1,141 units. All 1,132 passes and nine reviews matched the saved decisions. All historical format reports were positive, so the comparison cannot establish identical behavior on defective inputs. [Fault-injection tests](../tests/test_contract.py) exercise each group, including altered data with recomputed file hashes.

To check an existing batch with independent reports, pass its directory and workspace to the [comparison tool](../scripts/compare_contracts.py).

```bash
python -m scripts.compare_contracts workspace/merged/RUN --workspace workspace --full
```

The optional `--full` flag adds a second comparison against the complete source decisions in the manifest, including Ego videos. The tool validates checksums and episode identity, prefers the additional report, accepts historical external reports named `contract.json`, and rejects using the built-in report as its own baseline. The original recordings and historical reports are separate inputs. The commands above for a single unit can be run entirely on generated examples.
