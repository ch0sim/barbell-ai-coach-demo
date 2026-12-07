"""AI 코치 저장소 (SQLite, 표준 라이브러리만 사용).

테이블
- profile : key → JSON 값 (키, 체중, 수준, 목표, 주당 횟수)
- sets    : 세트 기록 한 줄 = 같은 중량·반복으로 한 세트 묶음 (sets 열이 세트 수)
- routine : 생성된 루틴(JSON). active=1 인 것이 현재 루틴
"""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "coach.db"

DEFAULT_PROFILE: dict[str, Any] = {
    "height_cm": 175.0,
    "body_mass_kg": 75.0,
    "level": "beginner",        # beginner | intermediate
    "goal": "strength",         # strength | hypertrophy | general
    "days_per_week": 3,
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS profile (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    exercise TEXT NOT NULL,
    weight_kg REAL NOT NULL,
    reps INTEGER NOT NULL,
    sets INTEGER NOT NULL DEFAULT 1,
    rpe REAL,
    note TEXT DEFAULT '',
    source TEXT DEFAULT 'chat',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS routine (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    start_date TEXT NOT NULL,
    plan TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1
);
"""


class CoachStore:
    def __init__(self, path: Path | str = DEFAULT_DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path)
        c.row_factory = sqlite3.Row
        return c

    # ------------------------------------------------------------------ 프로필
    def get_profile(self) -> dict[str, Any]:
        out = dict(DEFAULT_PROFILE)
        with self._conn() as c:
            for row in c.execute("SELECT key, value FROM profile"):
                out[row["key"]] = json.loads(row["value"])
        return out

    def update_profile(self, **fields: Any) -> dict[str, Any]:
        with self._conn() as c:
            for k, v in fields.items():
                if v is None:
                    continue
                c.execute("INSERT OR REPLACE INTO profile (key, value) VALUES (?, ?)",
                          (k, json.dumps(v, ensure_ascii=False)))
        return self.get_profile()

    # ------------------------------------------------------------------ 세트 기록
    def add_sets(self, exercise: str, weight_kg: float, reps: int, sets: int = 1,
                 rpe: float | None = None, note: str = "", day: str | None = None,
                 source: str = "chat") -> dict[str, Any]:
        day = day or date.today().isoformat()
        now = datetime.now().isoformat(timespec="seconds")
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO sets (date, exercise, weight_kg, reps, sets, rpe, note, source, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (day, exercise, float(weight_kg), int(reps), int(sets), rpe, note, source, now),
            )
            rid = cur.lastrowid
        return {"id": rid, "date": day, "exercise": exercise, "weight_kg": float(weight_kg),
                "reps": int(reps), "sets": int(sets), "rpe": rpe, "note": note}

    def list_sets(self, exercise: str | None = None, since: str | None = None,
                  limit: int = 200) -> list[dict[str, Any]]:
        q, args = "SELECT * FROM sets WHERE 1=1", []
        if exercise:
            q += " AND exercise = ?"
            args.append(exercise)
        if since:
            q += " AND date >= ?"
            args.append(since)
        q += " ORDER BY date DESC, id DESC LIMIT ?"
        args.append(limit)
        with self._conn() as c:
            return [dict(r) for r in c.execute(q, args)]

    def delete_last_set(self) -> dict[str, Any] | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM sets ORDER BY id DESC LIMIT 1").fetchone()
            if row is None:
                return None
            c.execute("DELETE FROM sets WHERE id = ?", (row["id"],))
            return dict(row)

    def training_dates(self, since: str | None = None) -> list[str]:
        q, args = "SELECT DISTINCT date FROM sets", []
        if since:
            q += " WHERE date >= ?"
            args.append(since)
        q += " ORDER BY date"
        with self._conn() as c:
            return [r["date"] for r in c.execute(q, args)]

    # ------------------------------------------------------------------ 루틴
    def save_routine(self, plan: dict[str, Any], start_date: str | None = None) -> dict[str, Any]:
        now = datetime.now().isoformat(timespec="seconds")
        start_date = start_date or date.today().isoformat()
        with self._conn() as c:
            c.execute("UPDATE routine SET active = 0")
            cur = c.execute("INSERT INTO routine (created_at, start_date, plan, active) VALUES (?, ?, ?, 1)",
                            (now, start_date, json.dumps(plan, ensure_ascii=False)))
            rid = cur.lastrowid
        return {"id": rid, "start_date": start_date, **plan}

    def active_routine(self) -> dict[str, Any] | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM routine WHERE active = 1 ORDER BY id DESC LIMIT 1").fetchone()
        if row is None:
            return None
        return {"id": row["id"], "start_date": row["start_date"], **json.loads(row["plan"])}

    # ------------------------------------------------------------------ 초기화
    def reset(self) -> None:
        with self._conn() as c:
            c.executescript("DELETE FROM sets; DELETE FROM routine; DELETE FROM profile;")
