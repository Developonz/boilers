"""Validate the inclusive end of a causal telemetry window."""


def unchanged_through(conn, boiler_id, revision, end, *, lock=False):
    """All intervening revisions must describe changes strictly after end (UTC)."""
    query = "SELECT revision FROM telemetry_revisions WHERE boiler_id=%s"
    if lock:
        query += " FOR SHARE"
    row = conn.execute(query, (boiler_id,)).fetchone()
    if not row or row["revision"] < revision:
        return False
    current = row["revision"]
    if current == revision:
        return True
    if end is None:
        return False
    # The primary key makes counting sufficient to detect missing journal entries.
    # A NULL boundary (e.g. a catalog change) invalidates every historical hour.
    safe = conn.execute("""
        SELECT count(*) AS n FROM telemetry_revision_changes
        WHERE boiler_id=%s AND revision>%s AND revision<=%s AND changed_from>%s
    """, (boiler_id, revision, current, end)).fetchone()
    return safe["n"] == current - revision
