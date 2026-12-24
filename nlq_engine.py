"""
FactoryCV — Natural Language Query Engine
Converts plain-English questions into SQL queries against the detections database.

Supports patterns like:
  - "How many people were without PPE between 8pm and 10pm?"
  - "Show violations on Tuesday"
  - "How many persons entered today?"
  - "Who was at camera entrance without hair mask?"
"""

import json
import re
import sqlite3
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
from urllib.error import URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from database import FactoryDB


class _RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class NLQEngine:
    """Pattern-based natural language to SQL query engine."""

    def __init__(self, db: FactoryDB, *, domain_context=(), model="qwen2.5:3b"):
        self.db = db
        self.domain_context = domain_context
        self.model = model

    def process_query(self, question: str, *, mode="auto") -> Dict[str, Any]:
        """
        Convert a natural language question to SQL, execute it, and return results.

        Returns:
            {
                "question": original question,
                "sql": generated SQL string,
                "params": SQL parameters,
                "results": list of result dicts,
                "summary": human-readable summary string
            }
        """
        q = question.strip().lower()

        if mode not in {"auto", "regex", "llm"}:
            raise ValueError("Invalid query mode.")
        if mode == "llm" or (mode == "auto" and not self._is_supported(q)):
            return self._process_local_query(question)

        if "compliance rate" in q or ("most violations" in q and "camera" in q):
            sql, params, description = self._build_analytics_query(q)
        elif self._is_tracking_query(q):
            sql, params, description = self._build_entry_exit_query(q)
        elif self._is_count_query(q):
            sql, params, description = self._build_count_query(q)
        elif self._is_person_query(q):
            sql, params, description = self._build_person_query(q)
        else:
            sql, params, description = self._build_listing_query(q)

        try:
            results = self.db.execute_query(sql, params)
            summary = self._generate_summary(results, description)
        except Exception as e:
            return {
                "question": question,
                "sql": sql,
                "params": list(params),
                "results": [],
                "summary": f"Error executing query: {str(e)}",
            }

        return {
            "question": question,
            "sql": sql,
            "params": list(params),
            "results": results,
            "summary": summary,
        }

    def _is_supported(self, q):
        # Grouped, comparative and custom checklist questions use the local model.
        if re.search(r"\b(?:each|per|grouped|compare|trend|average|why|since)\b", q):
            return False
        if "compliance rate" in q or ("most violations" in q and "camera" in q):
            return True
        if re.fullmatch(r"(?:count|how many|number of|total) (?:people|persons|workers)(?: are there)?[?.]?", q):
            return True
        if any(alert.replace("_", " ") in q for case in self.domain_context for alert in case["alert_types"]):
            return False
        if self._is_tracking_query(q):
            return True
        if self._extract_ppe_filter(q) is not None or self._extract_hair_mask_filter(q) is not None:
            return True
        filtered = self._extract_camera_filter(q) or self._parse_time_range(q)[0]
        if re.search(r"\bcamera\s+\w+", q) and not self._extract_camera_filter(q):
            return False
        return bool(
            self._extract_person_id(q)
            or re.search(r"\b(?:detections?|violations?|compliant)\b", q)
            or (filtered and re.search(r"\b(?:person|persons|people|worker|workers)\b", q))
        )

    def _request_local_sql(self, question, *, retry=False):
        instructions = (
            "Return JSON with one key, sql, containing a single SQLite SELECT over the supplied schema. "
            "Use local ISO-8601 timestamps (T separator), and json_extract for custom event metadata. "
            "Alias any scalar count as count and use LIMIT 100 for lists. "
            "If the question cannot be answered from this schema, return an empty sql string."
        )
        if retry:
            instructions += " The previous attempt had a SQLite syntax error. Recheck the statement."
        prompt = json.dumps({
            "schema": self.db.query_schema(),
            "checklists": self.domain_context,
            "question": question,
        })
        payload = json.dumps({
            "model": self.model, "prompt": prompt, "system": instructions,
            "format": "json", "stream": False, "options": {"temperature": 0, "num_predict": 320},
        }).encode()
        endpoint = "http://127.0.0.1:11434"
        opener = build_opener(ProxyHandler({}), _RejectRedirects())
        name = self.model if ":" in self.model.rsplit("/", 1)[-1] else f"{self.model}:latest"
        if name.lower().endswith((":cloud", "-cloud")):
            raise ValueError("Configure an installed local Ollama model.")
        with opener.open(Request(f"{endpoint}/api/tags"), timeout=5) as response:
            models = json.loads(response.read(256 * 1024))["models"]
        model = next((item for item in models if (item.get("model") or item.get("name")) == name), None)
        if not model or model.get("remote_host") or model.get("remote_model"):
            raise ValueError("Configure an installed local Ollama model.")
        req = Request(f"{endpoint}/api/generate", data=payload,
                      headers={"Content-Type": "application/json"})
        with opener.open(req, timeout=20) as response:
            body = json.loads(response.read(64 * 1024))
        sql = json.loads(body["response"])["sql"]
        if not isinstance(sql, str) or not sql.strip() or len(sql) > 4096:
            raise ValueError("The local model did not return a supported SELECT.")
        return sql.strip()

    def _process_local_query(self, question):
        output = {"question": question, "sql": "", "params": [], "results": [], "source": "ollama"}
        if not self.model:
            return {**output, "summary": "Local query mode is disabled."}
        for retry in (False, True):
            try:
                sql = self._request_local_sql(question, retry=retry)
                output["sql"] = sql
                rows = self.db.execute_query(sql, max_rows=101)
            except (URLError, TimeoutError):
                return {**output, "summary": "Local Ollama is unavailable or the configured model is missing."}
            except (ValueError, KeyError, TypeError):
                return {**output, "summary": "The local model was unavailable or did not return an allowed SELECT."}
            except sqlite3.OperationalError as error:
                message = str(error).lower()
                if not retry and ("syntax error" in message or "incomplete input" in message):
                    continue
                return {**output, "summary": "SQLite could not run the local query."}
            except sqlite3.Error:
                return {**output, "summary": "SQLite rejected the local query."}
            summary = self._generate_summary(rows[:100], "Local query")
            if len(rows) > 100:
                summary = "Local query returned more than 100 records. Showing the first 100."
            return {**output, "results": rows[:100], "summary": summary}
        return output

    # ── Query type detection ─────────────────────────────────────────────

    def _is_count_query(self, q: str) -> bool:
        return any(kw in q for kw in ["how many", "count", "total", "number of"])

    def _is_person_query(self, q: str) -> bool:
        return any(kw in q for kw in ["who was", "which person", "person id", "show person"])

    def _is_tracking_query(self, q: str) -> bool:
        return bool(re.search(
            r"\b(?:entered|entering|entries|came in|exited|left|went out|tracking log|"
            r"currently inside|currently present|are (?:\w+ )?inside|"
            r"(?:how many|who is|who's|show|list).*(?:inside|entered|exited))\b", q
        ))

    # ── Time parsing ─────────────────────────────────────────────────────

    def _parse_time_range(self, q: str) -> Tuple[Optional[str], Optional[str]]:
        """Extract time range from the query string."""
        now = datetime.now()
        start_time = None
        end_time = None

        if re.search(r"\b(?:last|past) (?:one |1 )?hour\b", q):
            return (now - timedelta(hours=1)).isoformat(), now.isoformat()

        date_match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", q)
        month_match = re.search(
            r"\b(january|february|march|april|may|june|july|august|september|october|november|december)"
            r" (\d{1,2})(?:,? (\d{4}))?\b", q
        )
        if date_match or month_match:
            try:
                if date_match:
                    day = datetime.fromisoformat(date_match[1])
                else:
                    month, day_number, year = month_match.groups()
                    day = datetime.strptime(f"{month} {day_number} {year or now.year}", "%B %d %Y")
                return day.isoformat(), day.replace(hour=23, minute=59, second=59, microsecond=999999).isoformat()
            except ValueError:
                return None, None

        # "between X and Y" or "from X to Y" with 12h format
        m = re.search(
            r'(?:between|from)\s+(\d{1,2})\s*(am|pm)?\s*(?:to|and)\s*(\d{1,2})\s*(am|pm)?',
            q
        )
        if m:
            h1, ap1, h2, ap2 = m.groups()
            h1 = int(h1)
            h2 = int(h2)
            if ap1 and ap1 == 'pm' and h1 != 12:
                h1 += 12
            elif ap1 and ap1 == 'am' and h1 == 12:
                h1 = 0
            if ap2 and ap2 == 'pm' and h2 != 12:
                h2 += 12
            elif ap2 and ap2 == 'am' and h2 == 12:
                h2 = 0
            date_str = now.strftime("%Y-%m-%d")
            start_time = f"{date_str}T{h1:02d}:00:00"
            end_time = f"{date_str}T{h2:02d}:00:00"
            return start_time, end_time

        # "X pm to Y pm" standalone
        m = re.search(
            r'(\d{1,2})\s*(am|pm)\s*to\s*(\d{1,2})\s*(am|pm)',
            q
        )
        if m:
            h1, ap1, h2, ap2 = m.groups()
            h1 = int(h1)
            h2 = int(h2)
            if ap1 == 'pm' and h1 != 12:
                h1 += 12
            elif ap1 == 'am' and h1 == 12:
                h1 = 0
            if ap2 == 'pm' and h2 != 12:
                h2 += 12
            elif ap2 == 'am' and h2 == 12:
                h2 = 0
            date_str = now.strftime("%Y-%m-%d")
            start_time = f"{date_str}T{h1:02d}:00:00"
            end_time = f"{date_str}T{h2:02d}:00:00"
            return start_time, end_time

        # "during morning/afternoon/evening/night"
        if "morning" in q:
            date_str = now.strftime("%Y-%m-%d")
            return f"{date_str}T06:00:00", f"{date_str}T12:00:00"
        if "afternoon" in q:
            date_str = now.strftime("%Y-%m-%d")
            return f"{date_str}T12:00:00", f"{date_str}T17:00:00"
        if "evening" in q:
            date_str = now.strftime("%Y-%m-%d")
            return f"{date_str}T17:00:00", f"{date_str}T21:00:00"
        if "night" in q:
            date_str = now.strftime("%Y-%m-%d")
            return f"{date_str}T21:00:00", f"{date_str}T23:59:59"

        # Day of week
        days = {
            "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
            "friday": 4, "saturday": 5, "sunday": 6,
        }
        for day_name, day_num in days.items():
            if day_name in q or f"on {day_name}" in q:
                current_day = now.weekday()
                delta = (current_day - day_num) % 7
                if delta == 0 and "last" in q:
                    delta = 7
                target_date = now - timedelta(days=delta)
                date_str = target_date.strftime("%Y-%m-%d")
                return f"{date_str}T00:00:00", f"{date_str}T23:59:59"

        # Relative dates
        if "today" in q:
            date_str = now.strftime("%Y-%m-%d")
            return f"{date_str}T00:00:00", f"{date_str}T23:59:59"

        if "yesterday" in q:
            yesterday = now - timedelta(days=1)
            date_str = yesterday.strftime("%Y-%m-%d")
            return f"{date_str}T00:00:00", f"{date_str}T23:59:59"

        if "last week" in q:
            start = now - timedelta(days=now.weekday() + 7)
            end = start + timedelta(days=6)
            return start.strftime("%Y-%m-%dT00:00:00"), end.strftime("%Y-%m-%dT23:59:59")

        if "this week" in q:
            start = now - timedelta(days=now.weekday())
            return start.strftime("%Y-%m-%dT00:00:00"), now.strftime("%Y-%m-%dT23:59:59")

        if "this month" in q:
            start = now.replace(day=1)
            return start.strftime("%Y-%m-%dT00:00:00"), now.strftime("%Y-%m-%dT23:59:59")

        if "last month" in q:
            first_of_this = now.replace(day=1)
            last_of_prev = first_of_this - timedelta(days=1)
            first_of_prev = last_of_prev.replace(day=1)
            return first_of_prev.strftime("%Y-%m-%dT00:00:00"), last_of_prev.strftime("%Y-%m-%dT23:59:59")

        return start_time, end_time

    # ── Filter extraction ────────────────────────────────────────────────

    def _extract_violation_filter(self, q: str) -> Optional[str]:
        """Determine if query is about violations or compliance."""
        violation_kws = ["without ppe", "no ppe", "missing ppe", "without helmet",
                         "no helmet", "without hair mask", "no hair mask",
                         "missing hair mask", "violation", "violations",
                         "non-compliant", "noncompliant"]
        compliant_kws = ["with ppe", "wearing ppe", "compliant", "safe", "with hair mask", "wearing hair mask"]

        for kw in violation_kws:
            if kw in q:
                return "violation"
        for kw in compliant_kws:
            if kw in q:
                return "compliant"
        return None

    def _extract_ppe_filter(self, q: str) -> Optional[bool]:
        """Check if query specifies PPE status."""
        if re.search(r"\b(?:without|no|missing) (?:hair ?(?:mask|net) and )?(?:ppe|helmet)\b", q):
            return False
        if any(kw in q for kw in ["with ppe", "wearing ppe", "has ppe", "with helmet"]):
            return True
        return None

    def _extract_hair_mask_filter(self, q: str) -> Optional[bool]:
        """Check if query specifies hair mask status."""
        if re.search(r"\b(?:without|no|missing) (?:(?:ppe(?: kit)?|helmet) and )?hair ?(?:mask|net)\b", q):
            return False
        if any(kw in q for kw in ["with hair mask", "wearing hair mask", "has hair mask"]):
            return True
        return None

    def _extract_camera_filter(self, q: str) -> Optional[str]:
        """Extract camera name/id filter."""
        m = re.search(r'camera\s*(\d+)', q)
        if m:
            return m.group(1)

        for name in ["entrance", "exit", "floor", "gate", "lobby", "warehouse"]:
            if name in q:
                return name
        return None

    def _extract_person_id(self, q: str) -> Optional[int]:
        """Extract person ID from query."""
        m = re.search(r'person\s*(?:id\s*)?(\d+)', q)
        if m:
            return int(m.group(1))
        return None

    @staticmethod
    def _equipment_condition(column):
        return (
            f"{column} = ? AND (metadata_json = '{{}}' "
            f"OR json_type(metadata_json, '$.{column}') IS NOT NULL)"
        )

    @staticmethod
    def _add_camera_condition(conditions, params, camera):
        if camera.isdigit():
            conditions.append("camera_id = ?")
            params.append(int(camera))
        else:
            conditions.append("camera_name LIKE ?")
            params.append(f"%{camera}%")

    def _build_analytics_query(self, q):
        conditions = ["1=1"]
        params = []
        start, end = self._parse_time_range(q)
        if start:
            conditions.append("timestamp >= ?")
            params.append(start)
        if end:
            conditions.append("timestamp <= ?")
            params.append(end)
        if "compliance rate" in q:
            camera = self._extract_camera_filter(q)
            if camera:
                self._add_camera_condition(conditions, params, camera)
            sql = """SELECT ROUND(100.0 * SUM(CASE WHEN status = 'violation' THEN 0 ELSE 1 END)
                            / COUNT(*), 1) AS compliance_rate FROM detections WHERE """
            return sql + " AND ".join(conditions), tuple(params), "Compliance rate"
        conditions.append("status = 'violation'")
        sql = f"""SELECT camera_id, camera_name, COUNT(*) AS count
                  FROM detections WHERE {' AND '.join(conditions)}
                  GROUP BY camera_id, camera_name ORDER BY count DESC, camera_id, camera_name LIMIT 1"""
        return sql, tuple(params), "Camera with the most violations"

    # ── Query builders ───────────────────────────────────────────────────

    def _build_count_query(self, q: str) -> Tuple[str, tuple, str]:
        """Build a COUNT query."""
        conditions = ["1=1"]
        params: list = []
        desc_parts: list = []

        start_time, end_time = self._parse_time_range(q)
        if start_time:
            conditions.append("timestamp >= ?")
            params.append(start_time)
        if end_time:
            conditions.append("timestamp <= ?")
            params.append(end_time)

        status_filter = self._extract_violation_filter(q)
        if status_filter:
            conditions.append("status = ?")
            params.append(status_filter)
            desc_parts.append(f"with status '{status_filter}'")

        ppe = self._extract_ppe_filter(q)
        if ppe is not None:
            conditions.append(self._equipment_condition("ppe_detected"))
            params.append(int(ppe))
            desc_parts.append("without PPE" if not ppe else "with PPE")

        hair = self._extract_hair_mask_filter(q)
        if hair is not None:
            conditions.append(self._equipment_condition("hair_mask_detected"))
            params.append(int(hair))
            desc_parts.append("without hair mask" if not hair else "with hair mask")

        cam = self._extract_camera_filter(q)
        if cam:
            self._add_camera_condition(conditions, params, cam)
            desc_parts.append(f"at camera '{cam}'")

        where = " AND ".join(conditions)

        if any(kw in q for kw in ["person", "people", "worker", "workers"]):
            sql = f"SELECT COUNT(DISTINCT person_id) as count FROM detections WHERE {where}"
            entity = "persons"
        else:
            sql = f"SELECT COUNT(*) as count FROM detections WHERE {where}"
            entity = "detections"

        time_desc = ""
        if start_time and end_time:
            time_desc = f" between {start_time} and {end_time}"

        description = f"Count of {entity} {' '.join(desc_parts)}{time_desc}"
        return sql, tuple(params), description

    def _build_person_query(self, q: str) -> Tuple[str, tuple, str]:
        """Build a query about specific persons."""
        conditions = ["1=1"]
        params: list = []

        person_id = self._extract_person_id(q)
        if person_id is not None:
            conditions.append("person_id = ?")
            params.append(person_id)

        start_time, end_time = self._parse_time_range(q)
        if start_time:
            conditions.append("timestamp >= ?")
            params.append(start_time)
        if end_time:
            conditions.append("timestamp <= ?")
            params.append(end_time)

        status_filter = self._extract_violation_filter(q)
        if status_filter:
            conditions.append("status = ?")
            params.append(status_filter)

        for column, value in (("ppe_detected", self._extract_ppe_filter(q)),
                              ("hair_mask_detected", self._extract_hair_mask_filter(q))):
            if value is not None:
                conditions.append(self._equipment_condition(column))
                params.append(int(value))
        camera = self._extract_camera_filter(q)
        if camera:
            self._add_camera_condition(conditions, params, camera)

        where = " AND ".join(conditions)
        sql = f"""SELECT DISTINCT person_id, camera_name, detection_type,
                         ppe_detected, hair_mask_detected, status,
                         MIN(timestamp) as first_seen, MAX(timestamp) as last_seen,
                         COUNT(*) as detection_count
                  FROM detections WHERE {where}
                  GROUP BY person_id, camera_name
                  ORDER BY last_seen DESC
                  LIMIT 100"""

        description = "Person details"
        return sql, tuple(params), description

    def _build_entry_exit_query(self, q: str) -> Tuple[str, tuple, str]:
        """Build a query about entry/exit tracking."""
        conditions = []
        params = []
        timestamp = None
        if re.search(r"\b(?:inside|present)\b", q):
            conditions.append("is_inside = 1")
            description = "Persons currently inside"
        elif re.search(r"\b(?:exit\w*|left|went out)\b", q):
            timestamp, description = "exit_time", "Person exits"
        elif re.search(r"\b(?:enter\w*|entries|entry|came in)\b", q):
            timestamp, description = "entry_time", "Person entries"
        else:
            timestamp, description = "last_seen", "Person tracking log"
        if timestamp:
            conditions.append(f"{timestamp} IS NOT NULL")
            start, end = self._parse_time_range(q)
            if start:
                conditions.append(f"{timestamp} >= ?")
                params.append(start)
            if end:
                conditions.append(f"{timestamp} <= ?")
                params.append(end)
        camera = self._extract_camera_filter(q)
        if camera and camera not in {"exit", "entrance"}:
            self._add_camera_condition(conditions, params, camera)
        where = " AND ".join(conditions)
        if self._is_count_query(q):
            sql = f"SELECT COUNT(DISTINCT person_id) AS count FROM person_tracking WHERE {where}"
        else:
            sql = f"SELECT * FROM person_tracking WHERE {where} ORDER BY {timestamp or 'last_seen'} DESC LIMIT 100"
        return sql, tuple(params), description

    def _build_listing_query(self, q: str) -> Tuple[str, tuple, str]:
        """Build a generic listing/search query."""
        conditions = ["1=1"]
        params: list = []

        start_time, end_time = self._parse_time_range(q)
        if start_time:
            conditions.append("timestamp >= ?")
            params.append(start_time)
        if end_time:
            conditions.append("timestamp <= ?")
            params.append(end_time)

        status_filter = self._extract_violation_filter(q)
        if status_filter:
            conditions.append("status = ?")
            params.append(status_filter)

        ppe = self._extract_ppe_filter(q)
        if ppe is not None:
            conditions.append(self._equipment_condition("ppe_detected"))
            params.append(int(ppe))

        hair = self._extract_hair_mask_filter(q)
        if hair is not None:
            conditions.append(self._equipment_condition("hair_mask_detected"))
            params.append(int(hair))

        cam = self._extract_camera_filter(q)
        if cam:
            self._add_camera_condition(conditions, params, cam)

        where = " AND ".join(conditions)
        sql = f"""SELECT * FROM detections WHERE {where}
                  ORDER BY timestamp DESC LIMIT 100"""

        description = "Detection records"
        return sql, tuple(params), description

    # ── Summary generation ───────────────────────────────────────────────

    def _generate_summary(self, results: List[Dict], description: str) -> str:
        """Generate a human-readable summary of the query results."""
        if not results:
            return f"No results found. ({description})"

        if len(results) == 1 and "compliance_rate" in results[0]:
            rate = results[0]["compliance_rate"]
            return f"{description}: {rate:.1f}%" if rate is not None else "No detections in that period."
        if len(results) == 1 and "camera_name" in results[0] and "count" in results[0]:
            return f"{description}: {results[0]['camera_name']} ({results[0]['count']})"
        if len(results) == 1 and "count" in results[0]:
            count = results[0]["count"]
            return f"{description}: {count}"

        return f"{description}: Found {len(results)} records."

    # ── Suggestions ──────────────────────────────────────────────────────

    @staticmethod
    def get_suggestions() -> List[str]:
        """Return example queries the user can try."""
        return [
            "How many people were without PPE today?",
            "Show violations between 8 pm and 10 pm",
            "How many workers without hair mask on Tuesday?",
            "Who was at camera entrance yesterday?",
            "How many people are currently inside?",
            "Show all violations this week",
            "Count people without PPE and hair mask during morning",
            "How many persons entered today?",
            "Show detections at camera 1 yesterday",
            "Total violations last week",
            "What is the compliance rate today?",
            "Which camera has the most violations?",
        ]
