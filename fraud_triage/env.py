"""Gym-style environment: the agent queries a database, then submits one answer."""
from __future__ import annotations

import sqlite3
import time

from .tasks import PROMPTS, answer_format, grade
from .world import SCHEMA, make_world

MAX_ROWS = 50
MAX_CELL = 200
QUERY_SECONDS = 2.0
_ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
            getattr(sqlite3, "SQLITE_RECURSIVE", 33)}


def _authorize(action, arg1, arg2, dbname, source):
    if action == sqlite3.SQLITE_FUNCTION and arg2 == "load_extension":
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK if action in _ALLOWED else sqlite3.SQLITE_DENY


class FraudTriageEnv:
    """reset(task, seed) -> observation; step(action) -> (observation, reward, done, info).

    Actions:
        {"tool": "sql", "query": "SELECT ..."}
        {"tool": "submit", "answer": {...}}
    """

    def __init__(self, max_steps: int = 12):
        self.max_steps = max_steps
        self._world = None
        self.done = True

    def reset(self, task: str, seed: int) -> str:
        if task not in PROMPTS:
            raise ValueError(f"unknown task {task!r}")
        self.task, self.steps, self.done = task, 0, False
        if self._world:
            self._world.db.close()
        self._world = make_world(seed)
        self._world.db.set_authorizer(_authorize)
        return (f"You are a fraud analyst with read-only SQLite access.\n\nTASK\n{PROMPTS[task]}\n\n"
                f"SCHEMA{SCHEMA}\nts_local is local time in the row's country; countries.utc_offset_min "
                f"converts it to UTC.\nQueries return at most {MAX_ROWS} rows. You have {self.max_steps} "
                f"steps including the submission, and one submission.\nAnswer format: {answer_format(task)}")

    def step(self, action) -> tuple[str, float, bool, dict]:
        if self.done:
            raise RuntimeError("episode is over; call reset()")
        self.steps += 1
        tool = action.get("tool") if isinstance(action, dict) else None
        if tool == "submit":
            self.done = True
            info = grade(self.task, action.get("answer"), self._world.truth[self.task])
            # The observation never reveals the grade, so transcripts cannot leak it.
            return "Submitted.", info["reward"], True, info
        obs = self._sql(action.get("query")) if tool == "sql" else \
            'Error: action must be {"tool": "sql", ...} or {"tool": "submit", ...}'
        if self.steps >= self.max_steps:
            self.done = True
            return obs, 0.0, True, {"reward": 0.0, "solved": False, "error": "step limit reached"}
        return f"{obs}\n[{self.max_steps - self.steps} steps left]", 0.0, False, {}

    def _sql(self, query) -> str:
        if not isinstance(query, str):
            return "Error: query must be a string"
        db, deadline = self._world.db, time.monotonic() + QUERY_SECONDS
        db.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
        try:
            cur = db.execute(query)
            rows = cur.fetchmany(MAX_ROWS + 1)
            header = " | ".join(d[0] for d in cur.description or [])
        except (sqlite3.Error, sqlite3.Warning, ValueError) as e:
            return f"Error: {e}"
        finally:
            db.set_progress_handler(None, 0)
        lines = [header] + [" | ".join(str(v)[:MAX_CELL] for v in row) for row in rows[:MAX_ROWS]]
        if len(rows) > MAX_ROWS:
            lines.append(f"... truncated at {MAX_ROWS} rows")
        return "\n".join(lines) if rows else f"{header}\n(no rows)"
