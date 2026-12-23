"""Turn one recorded run per task/model/mode into a Markdown scorecard.

python3 src/scorecard.py runs.jsonl --tasks task1 task2 task3 task4
Each JSON line contains task, model, mode, success, seconds and optional calls.
Count observed model calls only. Omit calls or use null if unavailable.
robot_commands counts executed actions. Earlier logs can provide the commands list.
"""

import argparse
import csv
import io
import json
import math
import sys
import tempfile
from pathlib import Path


COLUMNS = (("Astra", "Code"), ("Skydive", "Code"), ("Skydive", "Joystick"))


def render(rows, tasks=()):
    table = {task: {} for task in tasks}
    columns = [f"{model} · {mode}" for model, mode in COLUMNS]
    lookup = {(a.lower(), b.lower()): col for (a, b), col in zip(COLUMNS, columns)}
    for n, row in enumerate(rows, 1):
        try:
            task = row["task"].strip()
            column = lookup[row["model"].lower(), row["mode"].lower()]
            passed, seconds, calls = row["success"], row["seconds"], row.get("calls")
            if not task or (tasks and task not in table):
                raise ValueError(f"unexpected task {task!r}")
            if type(passed) is not bool or (calls is not None and (type(calls) is not int or calls < 0)):
                raise ValueError("expected boolean success and nonnegative integer or null calls")
            if type(seconds) not in (int, float) or seconds < 0 or not math.isfinite(seconds):
                raise ValueError("expected finite nonnegative seconds")
            count = row.get("robot_commands")
            actions = row.get("commands")
            if count is None and isinstance(actions, list):
                count = len(actions)
            if count is not None and (type(count) is not int or count < 0):
                raise ValueError("expected nonnegative integer robot_commands")
            if isinstance(actions, list) and count != len(actions):
                raise ValueError("robot_commands disagrees with command history")
            cells = table.setdefault(task, {})
            if column in cells:
                raise ValueError(f"duplicate run for {task} / {column}")
            usage = f"{calls} 次调用" if calls is not None else "调用不可见"
            if count is not None:
                usage += f" · {count} cmd"
            cells[column] = f"{'✓' if passed else '✗'} · {seconds:.1f}s · {usage}"
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            raise ValueError(f"run {n}: {exc}") from exc

    def line(values):
        return "| " + " | ".join(values) + " |"

    lines = [line(["任务", *columns]), line(["---"] + [":---:"] * len(columns))]
    for task, cells in table.items():
        label = " ".join(task.splitlines()).replace("|", r"\|")
        lines.append(line([label, *(cells.get(c, "—") for c in columns)]))
    return "\n".join(lines) + "\n\n每格依次为过关、用时、模型调用次数。— 表示未跑。cmd 单独记录实际执行的机器人指令数，批量代码逐条计数。模型调用次数不可见时不做估算。"


TASKS = ("precision", "door", "redirect", "stack")
CSV_FIELDS = (
    "run_id", "status", "seed", "task", "model", "mode", "attempt", "in_scorecard",
    "success", "seconds", "calls", "robot_commands", "tolerance_mm", "error_mm",
    "target_deg", "angle_deg", "backend",
)


def _replace_text(path, contents):
    """Prepare the complete file in the destination directory before swapping."""
    tmp = tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8",
                                      newline="", delete=False)
    try:
        with tmp:
            tmp.write(contents)
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def update_reports(logdir):
    """Rebuild the first-run comparison and all-attempts CSV from the local log."""
    folder = Path(logdir)
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / "runs.jsonl"
    groups, attempts = {}, {}
    modes = {(model.lower(), mode.lower()) for model, mode in COLUMNS}
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=CSV_FIELDS, extrasaction="ignore")
    writer.writeheader()
    if source.exists():
        with source.open(encoding="utf-8") as runs:
            for n, line in enumerate(runs, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("status", "finished") != "finished" or row.get("task") not in TASKS:
                    continue
                model, mode = str(row.get("model")).lower(), str(row.get("mode")).lower()
                if (model, mode) not in modes:
                    continue
                seed = row.get("seed")
                if seed is not None and (type(seed) is not int or seed < 0):
                    raise ValueError(f"runs.jsonl line {n}: invalid seed")
                key = (seed, row["task"], model, mode)
                attempt = attempts[key] = attempts.get(key, 0) + 1
                if row.get("robot_commands") is None and isinstance(row.get("commands"), list):
                    row["robot_commands"] = len(row["commands"])
                row.update(model=model, mode=mode, status="finished", attempt=attempt,
                           in_scorecard=(attempt == 1))
                if attempt == 1:
                    groups.setdefault(seed, []).append(row)
                writer.writerow(row)

    sections = ["# RUA Lab · Ablation", "每个 seed 下，每个任务和操作方式只计首次完赛，失败也计入。全部正式完赛记录见 results.csv。"]
    for seed in sorted(groups, key=lambda x: (x is None, x)):
        title = f"Seed {seed}" if seed is not None else "Seed 未记录"
        sections.extend([f"## {title}", render(groups[seed], TASKS)])
    if not groups:
        sections.extend(["暂无正式完赛记录。", render([], TASKS)])
    _replace_text(folder / "results.csv", buffer.getvalue())
    _replace_text(folder / "scorecard.md", "\n\n".join(sections) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=argparse.FileType("r", encoding="utf-8"),
                        nargs="?", default=sys.stdin)
    parser.add_argument("--tasks", nargs="+", default=(), help="ordered task IDs")
    args = parser.parse_args()
    try:
        print(render((json.loads(s) for s in args.file if s.strip()), args.tasks))
    except ValueError as exc:
        parser.error(str(exc))
