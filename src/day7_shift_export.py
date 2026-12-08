import csv
import json
import sqlite3
from pathlib import Path

DB_PATH = Path("outputs/vajra_alerts.db")
CSV_OUT = Path("outputs/vajra_shift_report.csv")


def export_shift_csv(db_path: Path = DB_PATH, csv_out: Path = CSV_OUT) -> int:
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    with sqlite3.connect(db_path) as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(frame_events)").fetchall()}
        if "acknowledged" not in cols:
            conn.execute("ALTER TABLE frame_events ADD COLUMN acknowledged INTEGER NOT NULL DEFAULT 0")
        if "prompts_used" not in cols:
            conn.execute("ALTER TABLE frame_events ADD COLUMN prompts_used TEXT DEFAULT ''")
        conn.commit()

        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, timestamp_utc, source_file, status, max_severity,
                   detection_count, inference_ms, sharpness_score,
                   COALESCE(acknowledged, 0) AS acknowledged,
                   COALESCE(prompts_used, '') AS prompts_used,
                   detections_json
            FROM frame_events
            ORDER BY id ASC
            """
        ).fetchall()

    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "event_id",
                "timestamp_utc",
                "source_file",
                "status",
                "severity",
                "acknowledged",
                "detection_count",
                "detected_hazards",
                "inference_ms",
                "sharpness_score",
                "prompts_used",
            ]
        )
        for r in rows:
            dets = json.loads(r["detections_json"])
            summary = "; ".join(f"{d['label']}:{d['confidence']}" for d in dets) or "none"
            writer.writerow(
                [
                    r["id"],
                    r["timestamp_utc"],
                    r["source_file"],
                    r["status"],
                    r["max_severity"],
                    "YES" if r["acknowledged"] else "NO",
                    r["detection_count"],
                    summary,
                    r["inference_ms"],
                    r["sharpness_score"],
                    r["prompts_used"],
                ]
            )
    return len(rows)


if __name__ == "__main__":
    count = export_shift_csv()
    print(f"[VAJRA] Exported {count} incident record(s) to {CSV_OUT}")
