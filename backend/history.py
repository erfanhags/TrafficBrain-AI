"""Optional persistent completed-job history. Artifacts stay on the jobs volume."""
import os


def history(job=None):
    url = os.getenv("DATABASE_URL")
    if not url:
        return {}
    import psycopg
    from psycopg.types.json import Jsonb
    with psycopg.connect(url, connect_timeout=5) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS traffic_jobs (id uuid PRIMARY KEY, payload jsonb NOT NULL)")
        if job:
            conn.execute("INSERT INTO traffic_jobs VALUES (%s,%s) ON CONFLICT (id) DO UPDATE SET payload=EXCLUDED.payload",
                         (job["id"], Jsonb(job)))
            return {}
        return {str(k): v for k, v in conn.execute(
            "SELECT id, payload FROM traffic_jobs ORDER BY payload->>'created_at'")}
