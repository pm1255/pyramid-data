"""Report local annotation progress across CLI and desktop processes."""

import fcntl
import json
from contextlib import contextmanager
from pathlib import Path

from ..storage import save


def active(root):
    folder = Path(root) / "annotations/.work"
    try:
        with (folder / "job.lock").open("rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                try:
                    return json.loads((folder / "live.json").read_bytes())
                except (FileNotFoundError, ValueError):
                    return {"state": "running", "total": 0, "done": 0}
    except FileNotFoundError:
        pass
    return None


@contextmanager
def progress(root, source, callback):
    folder = Path(root) / "annotations/.work"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "job.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("此工作区正在标注，请等待当前批次完成") from exc

        def update(done, total, episode):
            status = dict(state="running", done=done, total=total, source=source, episode=episode)
            save(folder / "live.tmp", status)
            (folder / "live.tmp").replace(folder / "live.json")
            if callback:
                callback(done, total, episode)

        try:
            save(
                folder / "live.json",
                dict(state="running", done=0, total=0, source=source, episode=""),
            )
            yield update
        finally:
            (folder / "live.json").unlink(missing_ok=True)
