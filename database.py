"""
FactoryCV — SQLite Database Layer
Thread-safe database for logging detections, alerts, person tracking,
and providing analytics and query retrieval.
"""

import json
import os
import sqlite3
import threading
from datetime import datetime
from time import monotonic
from typing import Any, Dict, List, Optional, Tuple, Union

_DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "factory_security.db"
)


class FactoryDB:
    """Thread-safe SQLite database for the Factory Security System."""

    def __init__(self, db_path: str = _DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._local = threading.local()
        self.init_db()

    def _get_conn(self) -> sqlite3.Connection:
        """Get a thread-local database connection."""
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._local.conn.row_factory = sqlite3.Row
            self._local.conn.execute("PRAGMA journal_mode=WAL")
            self._local.conn.execute("PRAGMA foreign_keys=ON")
        return self._local.conn

    def init_db(self) -> None:
        """Create all required tables and indexes."""
        with self._lock:
            conn = self._get_conn()
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    camera_id INTEGER NOT NULL DEFAULT 0,
                    camera_name TEXT NOT NULL DEFAULT 'Camera-0',
                    person_id INTEGER,
                    detection_type TEXT NOT NULL DEFAULT 'person',
                    ppe_detected BOOLEAN DEFAULT 0,
                    hair_mask_detected BOOLEAN DEFAULT 0,
                    confidence REAL DEFAULT 0.0,
                    bbox_left REAL DEFAULT 0.0,
                    bbox_top REAL DEFAULT 0.0,
                    bbox_width REAL DEFAULT 0.0,
                    bbox_height REAL DEFAULT 0.0,
                    frame_number INTEGER DEFAULT 0,
                    status TEXT DEFAULT 'unknown'
                );

                CREATE TABLE IF NOT EXISTS person_tracking (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id INTEGER NOT NULL,
                    camera_id INTEGER NOT NULL DEFAULT 0,
                    camera_name TEXT DEFAULT '',
                    first_seen TEXT,
                    last_seen TEXT,
                    entry_time TEXT,
                    exit_time TEXT,
                    is_inside BOOLEAN DEFAULT 1,
                    total_violations INTEGER DEFAULT 0,
                    UNIQUE(person_id, camera_id)
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    detection_id INTEGER,
                    alert_type TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    camera_name TEXT DEFAULT '',
                    description TEXT DEFAULT '',
                    acknowledged BOOLEAN DEFAULT 0,
                    FOREIGN KEY (detection_id) REFERENCES detections(id)
                );

                CREATE INDEX IF NOT EXISTS idx_detections_timestamp ON detections(timestamp);
                CREATE INDEX IF NOT EXISTS idx_detections_camera ON detections(camera_id);
                CREATE INDEX IF NOT EXISTS idx_detections_status ON detections(status);
                CREATE INDEX IF NOT EXISTS idx_detections_type ON detections(detection_type);
                CREATE INDEX IF NOT EXISTS idx_alerts_timestamp ON alerts(timestamp);
                CREATE INDEX IF NOT EXISTS idx_alerts_ack ON alerts(acknowledged);
                CREATE INDEX IF NOT EXISTS idx_person_tracking_pid ON person_tracking(person_id);
            """)
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                for table in ("detections", "alerts"):
                    columns = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
                    if "metadata_json" not in columns:
                        conn.execute(f"ALTER TABLE {table} ADD COLUMN metadata_json TEXT DEFAULT '{{}}'")

    def log_detection(
        self,
        camera_id: Union[int, str] = 0,
        camera_name: Optional[str] = None,
        detection_type: str = "person",
        confidence: float = 0.95,
        bbox: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
        person_id: Optional[int] = None,
        ppe_detected: Optional[bool] = None,
        hair_mask_detected: Optional[bool] = None,
        has_ppe: Optional[bool] = None,
        has_hair_mask: Optional[bool] = None,
        frame_number: int = 0,
        status: Optional[str] = None,
        timestamp: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> int:
        """Insert a detection record."""
        ts = timestamp or datetime.now().isoformat()

        # Handle camera identifier flexibility
        if isinstance(camera_id, str) and not camera_id.isdigit():
            cam_name = camera_name or camera_id
            cam_id = 0
        else:
            cam_id = int(camera_id) if str(camera_id).isdigit() else 0
            cam_name = camera_name or f"Camera-{cam_id}"

        # Resolve flags
        final_ppe = ppe_detected if ppe_detected is not None else (has_ppe if has_ppe is not None else False)
        final_hair = hair_mask_detected if hair_mask_detected is not None else (has_hair_mask if has_hair_mask is not None else False)

        # Resolve status
        if status is None:
            if not final_ppe or not final_hair:
                status = "violation"
            else:
                status = "compliant"

        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            bbox_left, bbox_top, bbox_width, bbox_height = bbox
        else:
            bbox_left = bbox_top = bbox_width = bbox_height = 0.0

        with self._lock:
            conn = self._get_conn()
            cursor = conn.execute(
                """INSERT INTO detections
                   (timestamp, camera_id, camera_name, person_id, detection_type,
                    ppe_detected, hair_mask_detected, confidence,
                    bbox_left, bbox_top, bbox_width, bbox_height,
                    frame_number, status, metadata_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    ts, cam_id, cam_name, person_id, detection_type,
                    int(bool(final_ppe)), int(bool(final_hair)), float(confidence),
                    float(bbox_left), float(bbox_top), float(bbox_width), float(bbox_height),
                    int(frame_number), status, json.dumps(metadata or {}),
                ),
            )
            self._commit(conn)
            return cursor.lastrowid

    def log_alert(
        self,
        alert_type: str = "PPE Violation",
        description: str = "",
        camera_name: Optional[str] = None,
        camera_id: Optional[Union[str, int]] = None,
        violation_type: Optional[str] = None,
        person_id: Optional[int] = None,
        detection_id: Optional[int] = None,
        timestamp: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> int:
        """Insert an alert record."""
        ts = timestamp or datetime.now().isoformat()
        cam = camera_name or (str(camera_id) if camera_id is not None else "Main")
        a_type = alert_type or violation_type or "Violation"

        if not description:
            if violation_type:
                description = f"Person #{person_id}: {violation_type} at {cam}"
            else:
                description = f"Security trigger detected at {cam}"

        with self._lock:
            conn = self._get_conn()
            cursor = conn.execute(
                """INSERT INTO alerts (detection_id, alert_type, timestamp, camera_name, description, acknowledged, metadata_json)
                   VALUES (?, ?, ?, ?, ?, 0, ?)""",
                (detection_id, a_type, ts, cam, description, json.dumps(metadata or {})),
            )
            self._commit(conn)
            return cursor.lastrowid

    def update_person_tracking(
        self,
        person_id: int,
        camera_id: Union[int, str] = 0,
        camera_name: str = "",
        timestamp: Optional[str] = None,
        is_entry: bool = True,
        **kwargs: Any,
    ) -> None:
        """Upsert person tracking record."""
        ts = timestamp or datetime.now().isoformat()
        cam_id = int(camera_id) if str(camera_id).isdigit() else 0
        cam_name = camera_name or f"Camera-{cam_id}"

        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT * FROM person_tracking WHERE person_id = ? AND camera_id = ?",
                (person_id, cam_id),
            ).fetchone()

            if row is None:
                conn.execute(
                    """INSERT INTO person_tracking
                       (person_id, camera_id, camera_name, first_seen, last_seen,
                        entry_time, exit_time, is_inside, total_violations)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)""",
                    (
                        person_id, cam_id, cam_name,
                        ts, ts,
                        ts if is_entry else None,
                        None if is_entry else ts,
                        int(is_entry),
                    ),
                )
            else:
                if is_entry:
                    conn.execute(
                        """UPDATE person_tracking
                           SET last_seen = ?,
                               entry_time = CASE WHEN is_inside = 1 THEN COALESCE(entry_time, ?) ELSE ? END,
                               exit_time = NULL, is_inside = 1
                           WHERE person_id = ? AND camera_id = ?""",
                        (ts, ts, ts, person_id, cam_id),
                    )
                else:
                    conn.execute(
                        """UPDATE person_tracking
                           SET last_seen = ?, exit_time = ?, is_inside = 0
                           WHERE person_id = ? AND camera_id = ?""",
                        (ts, ts, person_id, cam_id),
                    )
            conn.commit()

    def increment_violations(self, person_id: int, camera_id: int) -> None:
        """Record one logged violation for an existing person and camera."""
        with self._lock:
            conn = self._get_conn()
            conn.execute(
                """UPDATE person_tracking SET total_violations = COALESCE(total_violations, 0) + 1
                   WHERE person_id = ? AND camera_id = ?""",
                (person_id, camera_id),
            )
            self._commit(conn)

    def _commit(self, conn):
        if not getattr(self._local, "writing_event", False):
            conn.commit()

    def record_checklist_event(self, detection, alerts):
        """Persist a detection, its alerts and its violation count atomically."""
        with self._lock:
            conn = self._get_conn()
            self._local.writing_event = True
            try:
                with conn:
                    detection_id = self.log_detection(**detection)
                    for alert in alerts:
                        self.log_alert(detection_id=detection_id, **alert)
                    if alerts and detection["person_id"] is not None:
                        self.increment_violations(detection["person_id"], detection["camera_id"])
            finally:
                self._local.writing_event = False

    def get_detections(
        self,
        limit: int = 50,
        camera_id: Optional[Union[int, str]] = None,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        status: Optional[str] = None,
        detection_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Fetch detections with flexible filtering."""
        query = "SELECT * FROM detections WHERE 1=1"
        params: list = []

        if camera_id is not None:
            if str(camera_id).isdigit():
                query += " AND camera_id = ?"
                params.append(int(camera_id))
            else:
                query += " AND camera_name LIKE ?"
                params.append(f"%{camera_id}%")

        if start_time:
            query += " AND timestamp >= ?"
            params.append(start_time)
        if end_time:
            query += " AND timestamp <= ?"
            params.append(end_time)
        if status:
            query += " AND status = ?"
            params.append(status)
        if detection_type:
            query += " AND detection_type = ?"
            params.append(detection_type)

        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def get_recent_detections(self, limit: int = 50, **kwargs: Any) -> List[Dict[str, Any]]:
        """Alias for get_detections."""
        return self.get_detections(limit=limit, **kwargs)

    def get_alerts(
        self,
        limit: int = 50,
        unacknowledged_only: bool = False,
        start_time: Optional[str] = None,
        after_id: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Fetch alerts."""
        query = "SELECT * FROM alerts WHERE 1=1"
        params: list = []

        if unacknowledged_only:
            query += " AND acknowledged = 0"
        if start_time:
            query += " AND timestamp >= ?"
            params.append(start_time)

        if after_id is not None:
            query += " AND id > ? ORDER BY id ASC LIMIT ?"
            params.append(after_id)
        else:
            query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def get_recent_alerts(self, limit: int = 50, unacknowledged_only: bool = True) -> List[Dict[str, Any]]:
        """Alias for get_alerts."""
        return self.get_alerts(limit=limit, unacknowledged_only=unacknowledged_only)

    def acknowledge_alert(self, alert_id: int) -> bool:
        """Mark an alert as acknowledged."""
        with self._lock:
            conn = self._get_conn()
            cursor = conn.execute(
                "UPDATE alerts SET acknowledged = 1 WHERE id = ?", (alert_id,)
            )
            conn.commit()
            return cursor.rowcount > 0

    def get_person_log(self, person_id: Optional[int] = None, limit: int = 100) -> List[Dict[str, Any]]:
        """Fetch person entry/exit history."""
        query = "SELECT * FROM person_tracking"
        params: list = []
        if person_id is not None:
            query += " WHERE person_id = ?"
            params.append(person_id)
        query += " ORDER BY last_seen DESC LIMIT ?"
        params.append(limit)

        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def get_violation_stats(
        self,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Get aggregate statistics."""
        base = "FROM detections WHERE 1=1"
        params: list = []
        if start_time:
            base += " AND timestamp >= ?"
            params.append(start_time)
        if end_time:
            base += " AND timestamp <= ?"
            params.append(end_time)

        with self._lock:
            conn = self._get_conn()
            total = conn.execute(f"SELECT COUNT(*) as cnt {base}", params).fetchone()["cnt"]
            violations = conn.execute(
                f"SELECT COUNT(*) as cnt {base} AND status = 'violation'", params
            ).fetchone()["cnt"]
            no_ppe = conn.execute(
                f"SELECT COUNT(*) as cnt {base} AND ppe_detected = 0 AND (metadata_json = '{{}}' OR json_type(metadata_json, '$.ppe_detected') IS NOT NULL)", params
            ).fetchone()["cnt"]
            no_hair = conn.execute(
                f"SELECT COUNT(*) as cnt {base} AND hair_mask_detected = 0 AND (metadata_json = '{{}}' OR json_type(metadata_json, '$.hair_mask_detected') IS NOT NULL)", params
            ).fetchone()["cnt"]

        compliance_rate = ((total - violations) / total * 100.0) if total > 0 else 100.0
        return {
            "total_detections": total,
            "total_violations": violations,
            "no_ppe_count": no_ppe,
            "no_hair_mask_count": no_hair,
            "compliance_rate": round(compliance_rate, 1),
        }

    def get_stats(self) -> Dict[str, Any]:
        """Alias for get_violation_stats."""
        return self.get_violation_stats()

    def get_camera_stats(self) -> List[Dict[str, Any]]:
        """Get stats grouped by camera."""
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute("""
                SELECT camera_id, camera_name,
                       COUNT(*) as total_detections,
                       SUM(CASE WHEN status = 'violation' THEN 1 ELSE 0 END) as violations,
                       SUM(CASE WHEN status = 'compliant' THEN 1 ELSE 0 END) as compliant
                FROM detections
                GROUP BY camera_id, camera_name
                ORDER BY camera_id
            """).fetchall()
            return [dict(r) for r in rows]

    def get_cameras(self) -> List[Dict[str, Any]]:
        """Get list of active cameras."""
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute("""
                SELECT DISTINCT camera_id, camera_name,
                       MAX(timestamp) as last_active,
                       COUNT(*) as total_events
                FROM detections
                GROUP BY camera_id, camera_name
            """).fetchall()
            return [dict(r) for r in rows]

    def get_persons_inside(self) -> int:
        """Count distinct persons currently marked as inside."""
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT COUNT(DISTINCT person_id) as cnt FROM person_tracking WHERE is_inside = 1"
            ).fetchone()
            return row["cnt"] if row else 0

    def get_hourly_violations(self, date: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get violation counts grouped by hour."""
        if date is None:
            date = datetime.now().strftime("%Y-%m-%d")

        with self._lock:
            conn = self._get_conn()
            rows = conn.execute("""
                SELECT CAST(strftime('%H', timestamp) AS INTEGER) as hour,
                       COUNT(*) as count
                FROM detections
                WHERE date(timestamp) = ? AND status = 'violation'
                GROUP BY hour
                ORDER BY hour
            """, (date,)).fetchall()
            return [dict(r) for r in rows]

    _QUERY_TABLES = ("alerts", "detections", "person_tracking")
    _QUERY_FUNCTIONS = frozenset({
        "abs", "avg", "coalesce", "count", "date", "datetime", "ifnull", "instr",
        "json_extract", "json_type", "julianday", "length", "like", "lower", "max",
        "min", "nullif", "round", "strftime", "substr", "sum", "time", "total",
        "trim", "unixepoch", "upper",
    })

    def query_schema(self) -> str:
        """Return column definitions for the supported query tables."""
        with self._lock:
            conn = self._get_conn()
            return "\n".join(
                table + "(" + ", ".join(
                    f"{row['name']} {row['type']}" for row in conn.execute(f"PRAGMA table_info({table})")
                ) + ")" for table in self._QUERY_TABLES
            )

    @classmethod
    def _authorize_query(cls, action, arg1, arg2, schema, _source):
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if (
            action == sqlite3.SQLITE_READ
            and arg1 in cls._QUERY_TABLES
            and (schema == "main" or (schema is None and arg2 == ""))
        ):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and arg2 in cls._QUERY_FUNCTIONS:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    def execute_query(self, sql: str, params: tuple = (), *, max_rows=None) -> List[Dict[str, Any]]:
        """Run a single SELECT against the public analytics tables."""
        stripped = sql.strip().split(maxsplit=1)
        if not stripped or stripped[0].upper() != "SELECT":
            raise ValueError("Only SELECT queries are supported.")

        with self._lock:
            conn = self._get_conn()
            conn.set_authorizer(self._authorize_query)
            if max_rows is not None:
                deadline = monotonic() + 1.0
                conn.set_progress_handler(lambda: monotonic() >= deadline, 1000)
            try:
                cursor = conn.execute(sql, params)
                rows = cursor.fetchall() if max_rows is None else cursor.fetchmany(max_rows)
                return [dict(row) for row in rows]
            except sqlite3.Warning as error:
                raise ValueError("Only one SELECT query is supported.") from error
            finally:
                conn.set_progress_handler(None, 0)
                # DeepStream 7.0 uses Python 3.10, which cannot unset the callback with None.
                conn.set_authorizer(lambda *_: sqlite3.SQLITE_OK)
