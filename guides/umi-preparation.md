# Prepare UMI samples from an offline catalog

The [preparation script](../scripts/prepare_umi.py) makes an indexed set of episode JSON files for the [UMI adapter](../pyramid/umi.py). It reads a ZIP of previously exported numeric trajectories. Use [fetch_hifi.py](../scripts/fetch_hifi.py) for native HiFi Parquet shards. For a CPU-only trial without a catalog, follow the [generated demo](quickstart.md).

## Linux workflow

Run these commands from the repository root using the Python 3.12 environment in the quickstart. Set `CATALOG` to your own ZIP file. Use a fresh output directory for preparation. The default directories below are excluded from Git.

```sh
CATALOG=/data/catalog.zip
python -m scripts.prepare_umi "$CATALOG" --dest sources/umi
python -m scripts.prepare_umi "$CATALOG" --dest sources/umi --check
python -m pyramid run --input umi sources/umi --output workspace/umi
```

Preparation and verification run offline. The second command with `--check` recomputes the selected files and the manifest in memory, compares bytes with existing files and loads the results through the adapter. The last command writes a separate conversion batch with its quality report. A successful preparation only establishes that the records load.

The archive needs the following member layout, optionally under one top-level directory.

```text
catalog_samples/hh_hifi/0123456789/episode_000003/source.json
catalog_samples/hh_hy/0123456789/episode_000001/source.json
catalog_samples/hh_fastumi/0123456789/episode_000000/source.json
```

The ten-character unit ID uses lowercase hexadecimal digits. The six-digit episode number matches `episode.episode_index`. The source record must supply `unit`, `episode`, `info` and `data`. Include the sampling rate, codebase version, named features, source family metadata, gripper and pose conventions. This path accepts absolute end-effector poses with XYZ in metres and quaternions in xyzw order. The [fixture tests](../tests/test_prepare_umi.py) exercise all three families. GenRobot has a different action representation and is handled separately by the UMI adapter.

## What is kept

Each file is named `<family>-<unit ID>-<episode>.json`. Preparation copies the numeric signals, masks, task labels and relevant layout declarations in source order. It preserves the original poses. The adapter and conversion pipeline handle axis changes and the shared origin later. A pre-existing coordinate conversion marker causes preparation to stop.

The generated `manifest.json` records the archive basename and SHA-256, each ZIP member and SHA-256, the output file and SHA-256, the frame count and the reference dataset and license. Retain the original ZIP without renaming or repacking for byte-level checks. The loader also verifies each derived JSON against the manifest during normal import.

The tool reads selected members directly and never extracts archive paths. Each selected member may occupy up to 32 MiB uncompressed, with a default cumulative limit of 512 MiB. Adjust the cumulative limit with `--max-mib`. Preparation stages the complete set before publishing it to a fresh directory. Duplicate destinations, duplicate episode keys and invalid adapter inputs fail the run.

## Source boundaries

| Family | Reference release | Interpretation |
| --- | --- | --- |
| HiFi | [Simple World Lab / Simple AI](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K) · CC BY 4.0 | Check robot identity and the declared first-two-rows rotation layout. |
| Hy | [Tencent](https://huggingface.co/datasets/tencent/Hy-Embodied-0.5-VLA-Data) · CC BY 4.0 | Preserve measured gripper values and independent gripper commands. |
| FastUMI | [IPEC](https://huggingface.co/datasets/IPEC-COMMUNITY/FastUMI_100k_lerobot) · Apache 2.0 | Keep one- or two-hand values without assuming common calibrated axes. |

The [study](data-sources.md) used 12 catalog exports totaling 6,099 frames before merging with other inputs. Three HiFi episodes overlapped the native shard. Exact reconstruction requires the original intermediate exports, which are excluded from the repository. The manifest identifies reference releases. A matching schema or repository name cannot authenticate an intermediate archive.

Keep the generated files private until their contents and distribution terms are checked. The exporter drops camera configuration and unrelated fields, strips the source prefix through `/umi/`, and rejects recognizable path and credential patterns. Task labels, descriptions, filenames and member names can still identify the source. Review these fields and preserve credit, license and modification notices before sharing.
