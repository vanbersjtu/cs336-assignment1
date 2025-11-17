#!/usr/bin/env python3
"""Batch helper that fans out smoke_test.py over discovered HTML sources."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Sequence, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="批量运行 smoke_test.py，对目录下的 HTML 样本执行修复与评分流程。"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "/mnt/cache/liwenbo/grpo/examples/complete_examples_20251014/“一带一路”合作进展"
        ),
        help="待测试的 HTML 文件或目录。若目录下含有子目录，会自动检测包含 HTML 的子目录。",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/mnt/cache/liwenbo/smoke_outputs"),
        help="测试结果输出的根目录。",
    )
    parser.add_argument(
        "--model",
        default="/mnt/cache/liwenbo/data/model/Qwen/Qwen2.5-VL-7B-Instruct",
        help="传递给 smoke_test.py 的模型路径或名称。",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="传递给 smoke_test.py 的 --limit。",
    )
    parser.add_argument(
        "--num-candidates",
        type=int,
        default=4,
        help="传递给 smoke_test.py 的 --num-candidates。",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=4096,
        help="传递给 smoke_test.py 的 --max-new-tokens。",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="传递给 smoke_test.py 的 --temperature。",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="传递给 smoke_test.py 的 --top-p。",
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        help="传递给 smoke_test.py 的 --device-map。",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=5000,
        help="传递给 smoke_test.py 的 --timeout。",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅打印将要执行的命令，不真正运行。",
    )
    parser.add_argument(
        "--shard-level",
        choices=["dir", "file"],
        default="dir",
        help="dir: 以包含 HTML 的目录为粒度执行；file: 每个 HTML 文件单独执行一次。",
    )
    parser.add_argument(
        "--target-limit",
        type=int,
        default=None,
        help="仅处理前 N 个目标（按发现顺序），用于只抽样部分 PPT slide。",
    )
    parser.add_argument(
        "--max-parallel",
        type=int,
        default=1,
        help="最多并行启动的 smoke_test.py 进程数。",
    )
    parser.add_argument(
        "--gpu-ids",
        nargs="+",
        default=None,
        help="为并行任务循环分配的 GPU id 列表，例如 0 1 2 3 4 5 6 7。",
    )
    parser.add_argument(
        "--launch-delay",
        type=float,
        default=0.0,
        help="按任务顺序为每个子进程增加启动延迟（秒），用于错峰拉起浏览器和模型。",
    )
    return parser.parse_args()


def discover_targets(input_path: Path, shard_level: str) -> Sequence[Path]:
    if not input_path.exists():
        raise FileNotFoundError(f"输入路径不存在：{input_path}")
    if input_path.is_file():
        if input_path.suffix.lower() != ".html":
            raise ValueError(f"输入文件并非 HTML：{input_path}")
        return [input_path]

    html_files = sorted(input_path.rglob("*.html"))
    if not html_files:
        raise ValueError(f"在 {input_path} 下未找到任何 HTML 文件")

    if shard_level == "file":
        return html_files

    targets: List[Path] = []
    seen = set()

    has_direct_html = any(p.parent == input_path for p in html_files)
    if has_direct_html:
        targets.append(input_path)
        seen.add(input_path)

    for html_file in html_files:
        parent = html_file.parent
        if parent not in seen:
            targets.append(parent)
            seen.add(parent)

    return targets


def build_command(
    smoke_script: Path,
    target: Path,
    output_dir: Path,
    args: argparse.Namespace,
) -> List[str]:
    cmd: List[str] = [
        sys.executable,
        str(smoke_script),
        "--input",
        str(target),
        "--output",
        str(output_dir),
        "--model",
        args.model,
        "--num-candidates",
        str(args.num_candidates),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--temperature",
        str(args.temperature),
        "--top-p",
        str(args.top_p),
        "--device-map",
        args.device_map,
        "--timeout",
        str(args.timeout),
    ]
    if args.limit is not None:
        cmd.extend(["--limit", str(args.limit)])
    return cmd


def main() -> None:
    args = parse_args()

    if args.max_parallel < 1:
        raise ValueError("--max-parallel 必须 >= 1")

    input_path = args.input.expanduser().resolve()
    smoke_script = Path(__file__).with_name("smoke_test.py")
    if not smoke_script.exists():
        raise FileNotFoundError(f"未找到 smoke_test.py：{smoke_script}")

    targets = list(discover_targets(input_path, args.shard_level))
    if args.target_limit is not None:
        if args.target_limit < 1:
            raise ValueError("--target-limit 必须 >= 1")
        targets = targets[: args.target_limit]

    gpu_ids = None
    if args.gpu_ids:
        gpu_ids = [gid.strip() for gid in args.gpu_ids if gid.strip()]
        if not gpu_ids:
            gpu_ids = None

    if input_path.is_file():
        output_base = args.output_root.expanduser().resolve() / input_path.stem
    else:
        output_base = args.output_root.expanduser().resolve() / input_path.name

    output_base.mkdir(parents=True, exist_ok=True)

    tasks = []
    for idx, target in enumerate(targets):
        if input_path.is_file():
            target_output = output_base
        else:
            if args.shard_level == "file":
                try:
                    rel = target.relative_to(input_path).with_suffix("")
                except ValueError:
                    rel = Path(target.stem)
                target_output = output_base / rel
            else:
                if target == input_path:
                    target_output = output_base
                else:
                    try:
                        rel = target.relative_to(input_path)
                    except ValueError:
                        rel = Path(target.name)
                    target_output = output_base / rel
        target_output.mkdir(parents=True, exist_ok=True)

        cmd = build_command(smoke_script, target, target_output, args)
        gpu_id = None
        if gpu_ids:
            gpu_id = gpu_ids[idx % len(gpu_ids)]

        gpu_msg = f" (GPU {gpu_id})" if gpu_id is not None else ""
        print(f"[BATCH] Running smoke_test.py for {target} -> {target_output}{gpu_msg}")
        if args.dry_run:
            print("[BATCH] Dry-run command:", " ".join(cmd))
            continue

        tasks.append(
            {
                "cmd": cmd,
                "gpu_id": gpu_id,
                "desc": str(target),
                "delay": max(args.launch_delay * idx, 0.0),
            }
        )

    if args.dry_run or not tasks:
        return

    def run_task(task: dict) -> None:
        delay = task.get("delay", 0.0)
        if delay:
            time.sleep(delay)
        env = os.environ.copy()
        if task["gpu_id"] is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(task["gpu_id"])
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        subprocess.run(task["cmd"], check=True, env=env)

    def execute(task_list: List[dict], max_workers: int) -> Tuple[List[dict], List[Tuple[dict, Exception]]]:
        failed: List[Tuple[dict, Exception]] = []
        if max_workers <= 1:
            for task in task_list:
                try:
                    run_task(task)
                except Exception as exc:  # noqa: BLE001
                    print(f"[BATCH] 任务 {task['desc']} 串行执行失败：{exc}")
                    failed.append((task, exc))
            return task_list, failed

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_map = {executor.submit(run_task, task): task for task in task_list}
            for future in as_completed(future_map):
                task = future_map[future]
                try:
                    future.result()
                except Exception as exc:  # noqa: BLE001
                    print(f"[BATCH] 任务 {task['desc']} 并行执行失败：{exc}")
                    failed.append((task, exc))
        return task_list, failed

    pending = tasks
    max_workers = min(args.max_parallel, len(tasks))

    while pending:
        _, errors = execute(pending, max_workers)
        if not errors:
            break

        if max_workers > 1:
            next_workers = max(1, max_workers // 2)
            if next_workers < max_workers:
                print(
                    f"[BATCH] 并行度从 {max_workers} 降至 {next_workers}，对失败的 {len(errors)} 个任务重试。"
                )
            max_workers = next_workers
            pending = [task for task, _ in errors]
            continue

        task, exc = errors[0]
        raise RuntimeError(f"任务 {task['desc']} 多次失败") from exc


if __name__ == "__main__":
    main()
