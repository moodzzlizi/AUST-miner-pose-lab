r"""Command-line interface for the minimal miner-demo service.

Run from D:\kuangshan\miner_system with the prepared stgcn Python interpreter:

    python -m miner_demo.cli serve --port 8000
    python -m miner_demo.cli image --input PATH --out result.json
    python -m miner_demo.cli video --input PATH --out result.json
    python -m miner_demo.cli metadata --out metadata.json

The CLI shares DemoRuntime and the same preprocessing with the HTTP API.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _json_text(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)


def _write_json_atomic(path: str | Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(_json_text(payload))
            handle.write("\n")
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return path


def _percent(value: Any) -> str:
    try:
        return f"{100.0 * float(value):.1f}%"
    except (TypeError, ValueError):
        return "n/a"


def _format_image_summary(result: dict) -> list[str]:
    photo = result.get("photo") or {}
    people = photo.get("persons") or []
    wall = float(result.get("timings_ms_total") or result.get("performance", {}).get("wall_ms") or 0.0)
    lines = [f"照片 | status={result.get('status')} | {len(people)} 人 | {wall:.1f} ms"]
    for person in people:
        pid = person.get("person_id", "?")
        behavior = person.get("behavior")
        risk = person.get("risk")
        quality = person.get("keypoint_quality") or {}
        if behavior and risk:
            lines.append(
                f"  人员 {pid}: {behavior.get('name_cn')} [{behavior.get('name')}] "
                f"{_percent(behavior.get('probability'))} | "
                f"关键点均conf {float(quality.get('mean_keypoint_confidence', 0.0)):.3f} | "
                f"提示危险分 {float(risk.get('score', 0.0)):.1f} ({risk.get('level_cn')})"
            )
        else:
            lines.append(f"  人员 {pid}: 无有效关键点，未分类")
    for note in result.get("warnings") or []:
        lines.append(f"  提示: {note}")
    return lines


def _format_video_summary(result: dict) -> list[str]:
    video = result.get("video") or {}
    windows = video.get("window_predictions") or []
    tracks = video.get("tracks") or []
    lines = [
        f"视频 | status={result.get('status')} | {video.get('frame_count')} 帧 | "
        f"{len(tracks)} 条轨迹 | {len(windows)} 个时序窗口 | "
        f"{float(result.get('timings_ms_total') or 0.0):.1f} ms"
    ]
    perf = result.get("performance") or {}
    if perf.get("fps_end_to_end") is not None:
        lines.append(f"  端到端(含检测/RTMPose/跟踪/分类) FPS: {float(perf['fps_end_to_end']):.2f}")
    if windows:
        strongest = max(
            windows,
            key=lambda item: (float(item.get("probability") or 0.0), int(item.get("window_end_frame") or 0)),
        )
        lines.append(
            f"  高概率窗口: track {strongest.get('track_id')} "
            f"frames {strongest.get('window_start_frame')}-{strongest.get('window_end_frame')} -> "
            f"{strongest.get('name_cn')} {_percent(strongest.get('probability'))} | "
            f"提示危险分 {float(strongest.get('risk_score') or 0.0):.1f} ({strongest.get('risk_level')})"
        )
        last = max(windows, key=lambda item: (int(item.get("window_end_frame") or 0), int(item.get("window_start_frame") or 0)))
        lines.append(
            f"  最新窗口: track {last.get('track_id')} frames "
            f"{last.get('window_start_frame')}-{last.get('window_end_frame')} -> "
            f"{last.get('name_cn')} {_percent(last.get('probability'))}"
        )
    else:
        lines.append("  没有完整 T=8 连续同轨窗口，不能输出视频行为；骨架和点置信度仍可见。")
    for note in result.get("warnings") or []:
        lines.append(f"  提示: {note}")
    return lines


def _runtime_for(args: argparse.Namespace):
    from .config import load_config, ensure_dirs
    from .pipeline import DemoRuntime

    cfg = load_config(Path(args.config) if getattr(args, "config", None) else None)
    ensure_dirs(cfg)
    return DemoRuntime(cfg)


def _run_image(args: argparse.Namespace) -> int:
    runtime = _runtime_for(args)
    src = Path(args.input)
    result = runtime.analyze_image_file(src, src.name)
    for line in _format_image_summary(result):
        print(line)
    if args.out:
        saved = _write_json_atomic(args.out, result)
        print(f"JSON: {saved.resolve()}")
    else:
        print(_json_text(result))
    return 0


def _run_video(args: argparse.Namespace) -> int:
    runtime = _runtime_for(args)
    src = Path(args.input)
    result = runtime.analyze_video_file(src, src.name)
    for line in _format_video_summary(result):
        print(line)
    if args.out:
        saved = _write_json_atomic(args.out, result)
        print(f"JSON: {saved.resolve()}")
    else:
        print(_json_text(result))
    return 0


def _run_metadata(args: argparse.Namespace) -> int:
    runtime = _runtime_for(args)
    payload = runtime.metadata()
    if args.out:
        saved = _write_json_atomic(args.out, payload)
        print(f"metadata JSON: {saved.resolve()}")
    else:
        print(_json_text(payload))
    return 0


def _run_serve(args: argparse.Namespace) -> int:
    import uvicorn

    print(f"Demo: http://{args.host}:{args.port}/   API docs: http://{args.host}:{args.port}/docs")
    uvicorn.run("miner_demo.api:app", host=args.host, port=args.port, log_level=args.log_level)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m miner_demo.cli",
        description="矿工姿态与行为识别课程演示：图片走单帧 MLP，视频走 T=8 时序 STGCN（研究演示，不是安全告警系统）。",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="启动 FastAPI + 同源前端")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--log-level", default="info", choices=["critical", "error", "warning", "info", "debug"])
    serve.set_defaults(func=_run_serve)

    image = sub.add_parser("image", aliases=["photo"], help="分析一张照片：检测 -> RTMPose -> 单帧 MLP")
    image.add_argument("--input", required=True, help="照片文件路径（jpg/jpeg/png/bmp/webp）")
    image.add_argument("--out", help="可选：保存完整 result JSON 的路径；省略则输出到 stdout")
    image.add_argument("--config", help="可选：替代 demo.yaml 的配置文件路径")
    image.set_defaults(func=_run_image)

    video = sub.add_parser("video", help="分析一段视频：检测 -> RTMPose -> 跟踪 -> T=8 STGCN")
    video.add_argument("--input", required=True, help="视频文件路径（mp4/avi/mov/mkv/webm）")
    video.add_argument("--out", help="可选：保存完整 result JSON 的路径；省略则输出到 stdout")
    video.add_argument("--config", help="可选：替代 demo.yaml 的配置文件路径")
    video.set_defaults(func=_run_video)

    metadata = sub.add_parser("metadata", help="输出已加载模型/关键点/风险配置等元数据")
    metadata.add_argument("--out", help="可选：保存 metadata JSON 的路径")
    metadata.add_argument("--config", help="可选：替代 demo.yaml 的配置文件路径")
    metadata.set_defaults(func=_run_metadata)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
