from ..tools.paper_class import PaperInfo
from typing import Optional, List, Dict
from dataclasses import asdict
import sqlite3
import json
import time


class PersistentPriorityQueue:
    # %% SQLite-backed persistent priority queue for PaperInfo objects.

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._initialize_db()

    def _initialize_db(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS queue (
                paper_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                doi TEXT NOT NULL,
                priority REAL NOT NULL,
                status TEXT NOT NULL,
                paper_json TEXT NOT NULL,
                created_at REAL,
                updated_at REAL
            )
            """
        )

        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_priority ON queue(priority DESC)"
        )
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_status ON queue(status)")

        conn.commit()
        conn.close()

    # %% CORE OPERATIONS %%

    def push(
        self,
        paper: PaperInfo,
        priority: float,
        status: str = "queued",
    ) -> bool:
        # Insert or update a paper in the queue. Returns True if inserted/updated, False if skipped.
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        now = time.time()

        try:
            cursor.execute(
                """
                INSERT INTO queue (paper_id, title, doi, priority, status, paper_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(paper_id) DO UPDATE SET
                    priority=excluded.priority,
                    status=excluded.status,
                    paper_json=excluded.paper_json,
                    updated_at=excluded.updated_at
                """,
                (
                    paper.paper_id,
                    paper.title,
                    paper.doi,
                    float(priority),
                    status,
                    json.dumps(asdict(paper)),
                    now,
                    now,
                ),
            )
            conn.commit()
            return True

        except Exception as e:
            print(f"❌ Failed to push paper {paper.paper_id}: {e}")
            return False
        finally:
            conn.close()

    def pop(self) -> Optional[PaperInfo]:
        # Pop the highest-priority queued paper and mark it as 'processing'.
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            cursor.execute(
                """
                SELECT paper_id, paper_json
                FROM queue
                WHERE status = 'queued'
                ORDER BY priority DESC
                LIMIT 1
                """
            )
            row = cursor.fetchone()

            if not row:
                return None

            paper_id, paper_json = row

            cursor.execute(
                """
                UPDATE queue
                SET status = 'processing', updated_at = ?
                WHERE paper_id = ?
                """,
                (time.time(), paper_id),
            )

            conn.commit()
            return PaperInfo(**json.loads(paper_json))

        finally:
            conn.close()

    # %% STATUS MANAGEMENT %%

    def _update_status(self, paper_id: str, status: str):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE queue
            SET status = ?, updated_at = ?
            WHERE paper_id = ?
            """,
            (status, time.time(), paper_id),
        )
        conn.commit()
        conn.close()

    def mark_failed(self, paper_id: str):
        self._update_status(paper_id, "failed")

    def mark_done(self, paper_id: str):
        self._update_status(paper_id, "done")

    def mark_ignored(self, paper_id: str):
        self._update_status(paper_id, "ignored")

    def mark_survey(self, paper_id: str):
        self._update_status(paper_id, "survey")

    # %% INSPECTION / METRICS

    def check_duplicate(self, paper: PaperInfo) -> bool:
        # Pop the highest-priority queued paper and mark it as 'processing'.
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            cursor.execute(
                """
                SELECT paper_id, paper_json
                FROM queue
                WHERE title = ? OR doi = ?
                ORDER BY priority DESC
                LIMIT 1
                """,
                (paper.title, paper.doi),
            )
            row = cursor.fetchone()
            conn.commit()

            if not row:
                return False  # paper not exists

            return True  # paper exists

        finally:
            conn.close()

    def size(self, status: Optional[str] = None) -> int:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        if status:
            cursor.execute("SELECT COUNT(*) FROM queue WHERE status = ?", (status,))
        else:
            cursor.execute("SELECT COUNT(*) FROM queue")

        count = cursor.fetchone()[0]
        conn.close()
        return count

    def list_top(self, n: int = 10) -> List[Dict]:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            """
            SELECT priority, paper_json
            FROM queue
            WHERE status = 'queued'
            ORDER BY priority DESC
            LIMIT ?
            """,
            (n,),
        )

        rows = cursor.fetchall()
        conn.close()

        return [
            {"priority": priority, "paper": json.loads(paper_json)}
            for priority, paper_json in rows
        ]
