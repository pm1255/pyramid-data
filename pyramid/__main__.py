import argparse
import json
import sys
from pathlib import Path

from .checks import check
from .pipeline import DEFAULT_OUTPUT, TYPES, queue, render, run


def main():
    p = argparse.ArgumentParser(description="具身数据金字塔 · 转换与分型质检")
    p.add_argument(
        "command",
        choices=[
            "run",
            "platform",
            "check",
            "serve",
            "render",
            "analyze",
            "merge",
            "annotate",
            "verify-annotations",
            "recheck-annotations",
            "domain-ratio",
        ],
    )
    p.add_argument(
        "--input",
        nargs=2,
        action="append",
        metavar=("ADAPTER", "PATH"),
        help="输入类型 " + " / ".join(TYPES) + "，可重复",
    )
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument(
        "--qa-dir", type=Path, help="额外运行指定本地安装的 embody-data-qa 格式检查"
    )
    p.add_argument("--unit", type=Path)
    p.add_argument("--port", type=int, default=8741)
    p.add_argument("--open", action="store_true")
    p.add_argument(
        "--platform",
        action="store_true",
        help="服务启动时启用四层强制流程，并在标注后执行最终质检",
    )
    p.add_argument("--config", type=Path, help="标注 JSON 配置")
    p.add_argument(
        "--source", choices=["current", "merged", "hifi-part"], default="current"
    )
    p.add_argument("--only", action="append", help="仅标注指定片段 ID，可重复")
    p.add_argument("--limit", type=int, help="最多处理多少条")
    p.add_argument("--annotate", action="store_true", help="转换和质检完成后自动标注")
    p.add_argument(
        "--render-reports", action="store_true", help="复验标注的同时刷新网页版报告"
    )
    p.add_argument("--seed", type=int, default=42, help="分析实验的固定种子")
    p.add_argument("--recipe", type=Path, help="分析工作台导出的自定义配比 JSON")
    p.add_argument(
        "--domain-metrics",
        type=Path,
        help="域级 loss、仿真成功率和梯度指标 JSON",
    )
    p.add_argument("--rounds", type=int, help="域配比自回归更新轮数")
    a = p.parse_args()
    if a.command == "analyze":
        from .analysis import build

        result = build(
            a.output,
            seed=a.seed,
            custom_path=a.recipe,
            domain_metrics_path=a.domain_metrics,
            progress=print,
        )
        report = result["proxy"]
        print(a.output / "analysis/index.html")
        print(result["run"], report["splits"], report["selected"] or report["reason"])
        return 0
    if a.command == "domain-ratio":
        if not a.domain_metrics:
            print("domain-ratio 需要 --domain-metrics", file=sys.stderr)
            return 2
        from . import domain_mixing

        report = domain_mixing.from_path(
            a.domain_metrics,
            steps=a.rounds or domain_mixing.DEFAULT_STEPS,
        )
        folder = a.output / "ratio"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "domain_mix.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    if a.command == "platform":
        from .annotation.config import Settings
        from .platform import PlatformRunError, run as run_platform

        try:
            report = run_platform(
                a.input or queue(),
                a.output,
                a.qa_dir,
                config=Settings.load(a.config),
                only=a.only,
                limit=a.limit,
                progress=lambda stage, done, total, name: print(
                    f"[{stage}] {done}/{total} {name}", flush=True
                ),
            )
        except PlatformRunError as exc:
            print(json.dumps(exc.report, ensure_ascii=False, indent=2), file=sys.stderr)
            return 2
        print(
            json.dumps(
                {
                    "status": report["status"],
                    "run_id": report["run_id"],
                    "conversion": report["conversion"],
                    "annotation": report["annotation"],
                    "verification": report["verification"],
                    "platform_manifest": str(a.output / "platform.json"),
                },
                ensure_ascii=False,
            )
        )
        return 0
    if a.command == "recheck-annotations":
        from .annotation.driver import recheck

        report = recheck(a.output)
        print(report["token"], report["totals"])
        return 0
    if a.command == "verify-annotations":
        from .annotation.driver import verify

        print(
            f"标注与源数据校验通过，共 {verify(a.output, render=a.render_reports)} 条"
        )
        return 0

    def run_labels():
        from .annotation.config import Settings
        from .annotation.driver import annotate

        def progress(done, total, name):
            if (
                total < 50
                or done % 50 == 0
                or done == total
                or name.startswith(("sim/", "ego/"))
            ):
                print(f"[{done}/{total}] {name}", flush=True)

        report = annotate(
            a.output,
            Settings.load(a.config),
            a.source,
            only=a.only,
            limit=a.limit,
            progress=progress,
        )
        print(a.output / "annotations" / "runs" / report["token"] / "index.html")
        print(
            json.dumps(
                {k: report.get(k) for k in ("elapsed_s", "totals", "warnings")},
                ensure_ascii=False,
            )
        )
        if report["errors"]:
            print(
                f"{len(report['errors'])} 条异常",
                json.dumps(report["errors"][:8], ensure_ascii=False),
                file=sys.stderr,
            )
            return 2
        return 1 if report.get("warnings") else 0

    if a.command == "annotate":
        return run_labels()
    if a.qa_dir and not (a.qa_dir / "core/anomalies/dataset/format").is_dir():
        p.error("找不到本地质检项目")
    if a.command == "merge":
        from .merge import merge

        dest, stats = merge(a.output)
        print(dest, stats)
        return 0
    if a.command == "serve":
        from .server import serve

        return serve(a)
    if a.command == "render":
        t = json.loads((a.output / "current.json").read_text())["token"]
        audit = a.output / "runs" / t / "audit.json"
        if a.output.parent.name == "merged" and a.output.name == t:
            audit = a.output / "audit.json"
        render(json.loads(audit.read_text()), a.output)
        return 0
    if a.command == "check":
        if not a.unit:
            p.error("check 需要 --unit")
        _, report = check(a.unit, a.qa_dir, persist=False)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return int(report["status"] != "pass")
    jobs = a.input or queue()
    batch = run(jobs, a.output, a.qa_dir)
    n = len(batch["rows"])
    print(
        f"{a.output / 'runs' / batch['token']} · {n} episodes · {len(batch['errors'])} import errors"
    )
    labeling = run_labels() if n and a.annotate else 0
    if not n or batch["errors"]:
        return 2
    return labeling or int(any(row["status"] == "fail" for row in batch["rows"]))


if __name__ == "__main__":
    sys.exit(main())
