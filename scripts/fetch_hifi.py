"""Pin the upstream Parquet by content, extract 3 whole episodes, keep #0 as a cross-check."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

REPO = "simple-world-lab/HiFi-UMI-2K"
PART = "chunk-0000/part-0000"
SHA = {
    "data/chunk-000/file-000.parquet": "265923cb57989e33965c635ffae57a2a9f412c1af0b3b3206936813518cf36a4",
    "meta/info.json": "a7f45a6b027a7da40c645cd97e311bdecd04e64a882fc3db13f68489c5a2195e",
    "meta/tasks.parquet": "4df1dd507a5a7e48a7044b8f03d32c67d0823b0441932e62467bdd512d5667bd",
}


def verify(files):
    for key, value in files.items():
        with value.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != SHA[key]:
            raise ValueError(f"Source checksum mismatch: {key}")


def extract(files, target):
    verify(files)
    target.mkdir(exist_ok=True, parents=True)
    table = pq.read_table(files["data/chunk-000/file-000.parquet"])
    subset = table.filter(pc.is_in(table["episode_index"], value_set=pa.array([0, 1, 3])))
    pq.write_table(subset, target / "sample.parquet", compression="zstd")
    tasks = pq.read_table(files["meta/tasks.parquet"]).to_pylist()
    info = json.loads(files["meta/info.json"].read_text())
    payload = {k: info[k] for k in ["robot_type", "fps", "state_layout", "action_layout"]}
    payload.update(
        tasks={str(t["task_index"]): t["task"] for t in tasks},
        repo=REPO,
        source_sha256=SHA,
        source_part=PART,
        sample_sha256=hashlib.sha256((target / "sample.parquet").read_bytes()).hexdigest(),
        conversion_ids=[1, 3],
        cross_check_id=0,
        author="Simple AI",
        license="CC-BY-4.0",
    )
    (target / "source.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--host", choices=["huggingface.co", "hf-mirror.com"], default="huggingface.co")
    p.add_argument("--verify-only", action="store_true")
    p.add_argument(
        "--keep-part", action="store_true", help="保留完整原生数值分片和任务、格式元数据"
    )
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1] / "sources"
    part = root / "hifi-native" / PART
    if a.verify_only:
        verify({key: part / key for key in SHA})
        sample = root / "hifi"
        manifest = json.loads((sample / "source.json").read_text())
        if (
            manifest["source_sha256"] != SHA
            or manifest["sample_sha256"]
            != hashlib.sha256((sample / "sample.parquet").read_bytes()).hexdigest()
        ):
            raise ValueError("HiFi 离线样本校验失败")
        print("SHA-256 OK HiFi-UMI native part and sample")
        raise SystemExit
    with TemporaryDirectory() as tmp:
        files = {}
        for key in SHA:
            url = f"https://{a.host}/datasets/{REPO}/resolve/main/{PART}/{key}"
            files[key] = Path(tmp) / Path(key).name
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--proto",
                    "=https",
                    "--max-time",
                    "240",
                    "--max-filesize",
                    "85000000",
                    "-o",
                    str(files[key]),
                    url,
                ],
                check=True,
            )
        if a.keep_part:
            verify(files)
            for key, path in files.items():
                dst = part / key
                if dst.exists():
                    verify({key: dst})
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                with path.open("rb") as src, dst.open("xb") as out:
                    shutil.copyfileobj(src, out)
        extract(files, root / "hifi")
