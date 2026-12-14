"""Every run is stored in SQLite, so models can be compared with plain SQL.
Answer text is not stored: it quotes a copyrighted textbook."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id            INTEGER PRIMARY KEY,
    batch         TEXT NOT NULL,      -- one evaluation or CLI call
    ts            TEXT NOT NULL,
    model         TEXT NOT NULL,
    kind          TEXT NOT NULL,      -- 'adhoc', 'answerable' or 'out_of_scope'
    question_id   TEXT,
    found         INTEGER,
    attempts      INTEGER,
    searches      INTEGER,
    n_sections    INTEGER,
    citations     TEXT,               -- JSON list of section ids
    citations_ok  INTEGER,
    gold_retrieved INTEGER,
    cited_gold    INTEGER,
    coverage      REAL,               -- share of expected key points in the answer
    input_tokens  INTEGER,
    output_tokens INTEGER,
    latency_s     REAL,
    error         TEXT
);
"""

REPORT = """
SELECT model,
       SUM(kind = 'answerable')                                   AS n_answerable,
       AVG(CASE WHEN kind = 'answerable' THEN coverage END)       AS key_point_coverage,
       AVG(CASE WHEN kind = 'answerable' THEN cited_gold END)     AS cited_gold,
       AVG(CASE WHEN kind = 'answerable' THEN gold_retrieved END) AS gold_retrieved,
       AVG(CASE WHEN kind = 'answerable' THEN 1 - found END)      AS wrong_refusal,
       AVG(CASE WHEN kind = 'out_of_scope' THEN 1 - found END)    AS correct_refusal,
       AVG(citations_ok)                                          AS citations_ok,
       AVG(n_sections)                                            AS sections_seen,
       AVG(latency_s)                                             AS latency_s,
       AVG(input_tokens)                                          AS input_tokens,
       AVG(output_tokens)                                         AS output_tokens,
       SUM(error IS NOT NULL)                                     AS errors
FROM runs
WHERE batch = ?
GROUP BY model
ORDER BY model;
"""


def connect(path: str) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.execute(SCHEMA)
    return con


def new_batch() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%f")


def log(path: str, batch: str, record: dict, kind: str = "adhoc", question_id: str | None = None,
        **scores) -> None:
    row = {
        "batch": batch,
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": record["model"],
        "kind": kind,
        "question_id": question_id,
        "error": record.get("error"),
    }
    if "error" not in record:
        row.update(
            found=int(record["found"]), attempts=record["attempts"], searches=len(record["queries"]),
            n_sections=len(record["retrieved"]), citations=json.dumps(record["citations"]),
            citations_ok=int(not record["problem"]), input_tokens=record["input_tokens"],
            output_tokens=record["output_tokens"], latency_s=record["latency_s"], **scores,
        )
    columns = ", ".join(row)
    marks = ", ".join("?" for _ in row)
    with closing(connect(path)) as con, con:
        con.execute(f"INSERT INTO runs ({columns}) VALUES ({marks})", list(row.values()))


def report(path: str, batch: str) -> list[dict]:
    with closing(connect(path)) as con:
        con.row_factory = sqlite3.Row
        return [dict(r) for r in con.execute(REPORT, (batch,))]
