"""Per-episode checkpoints for the local Panda ablation console."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
from uuid import uuid4

from replay import export_replay
from scorecard import update_reports


def _atomic(path, data):
    temp = path.with_suffix(path.suffix + '.part')
    try:
        temp.write_bytes(data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


class Episode:
    """Record only public camera images and executed actions of a scored run."""

    def __init__(self, root, state):
        self.root = Path(root)
        now = datetime.now(timezone.utc)
        self.started_at = now.isoformat()
        self.id = (f"{now:%Y%m%dT%H%M%SZ}_{state['task']}_{state['model']}_"
                   f"{state['mode']}_s{state['seed']}_{uuid4().hex[:8]}")
        self.folder = self.root / 'episodes' / self.id
        (self.folder / 'frames').mkdir(parents=True, exist_ok=False)
        self.status = 'saving'
        self.replay = None
        self.video = None
        self.finished = False
        self.last_step = None
        self.frames = 0
        self.times = []
        self.initial_goal = state['goal']

    def public(self):
        return dict(run_id=self.id, status=self.status, replay=self.replay, video=self.video)

    def frame(self, step, jpeg):
        # A command boundary and the periodic observer can share the same tick.
        if self.last_step == step or self.finished:
            return
        try:
            _atomic(self.folder / 'frames' / f'{self.frames:06d}.jpg', jpeg)
            self.frames += 1
            self.last_step = step
        except OSError:
            if self.status != 'error':
                logging.exception("Frame write failed for %s", self.id)
            self.status = 'error'

    def _record(self, state, history, status):
        fields = ('task', 'model', 'mode', 'seed', 'seconds', 'calls', 'success',
                  'robot_commands', 'goal', 'step', 'stage', 'tolerance_mm',
                  'error_mm', 'angle_deg', 'target_deg', 'lifted', 'contact')
        row = {k: state[k] for k in fields if k in state}
        row.update(run_id=self.id, started_at=self.started_at, backend='local-panda',
                   status=status, commands=history, command_seconds=self.times,
                   initial_goal=self.initial_goal, frame_count=self.frames)
        return row

    def _write(self, row):
        try:
            data = json.dumps(row, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
            _atomic(self.folder / 'run.json', data.encode())
        except OSError:
            logging.exception("Checkpoint failed for %s", self.id)
            self.status = 'error'

    def checkpoint(self, state, history):
        if history:
            self.times.append(state['seconds'])
        self._write(self._record(state, history, 'in_progress'))

    def end(self, state, history, status):
        if self.finished:
            return
        self.finished = True
        row = self._record(state, history, status)
        self._write(row)
        if status == 'finished':
            try:
                with (self.root / 'runs.jsonl').open('a', encoding='utf-8') as out:
                    out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                    out.flush()
                    os.fsync(out.fileno())
                update_reports(self.root)
                if self.status != 'error':
                    self.status = 'saved'
            except (OSError, ValueError, TypeError, AttributeError):
                logging.exception("Score log or report failed for %s", self.id)
                self.status = 'error'
        self.replay = 'pending'
        try:
            row['replay'] = self.video = export_replay(self.folder)
            self.replay = 'ready'
        except Exception:
            # Never undo a completed score because a video codec is missing.
            logging.exception("Replay failed for %s", self.id)
            self.replay = 'error'
            row['replay'] = None
        self._write(row)
