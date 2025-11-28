import sqlite3
from typing import Any, Dict, List, Tuple, Optional

class SQLiteTool:
    """
    Thin wrapper around sqlite3.

    - run_query(sql): executes SQL and returns a dict:
      {
        "columns": [...],
        "rows": [...],
        "error": None or str,
        "raw_sql": sql
      }
    """

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def run_query(self, sql: str) -> Dict[str, Any]:
        sql = sql.strip()
        if not sql:
            return {"columns": [], "rows": [], "error": "Empty SQL", "raw_sql": sql}

        try:
            conn = self._connect()
            cur = conn.cursor()
            cur.execute(sql)
            rows = cur.fetchall()
            columns = [desc[0] for desc in cur.description] if cur.description else []
            conn.close()
            return {
                "columns": columns,
                "rows": [tuple(r) for r in rows],
                "error": None,
                "raw_sql": sql,
            }
        except Exception as e:
            return {
                "columns": [],
                "rows": [],
                "error": str(e),
                "raw_sql": sql,
            }
