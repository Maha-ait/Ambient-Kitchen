"""Execute the actual Room history query against its exported SQLite schema.

This host check covers ordering/pagination, not Android UI or Room lifecycle.
"""
import json
from pathlib import Path
import re
import sqlite3


def main():
    app = Path(__file__).resolve().parents[1] / "app"
    source = (app / "src/main/java/in/offline/retailscanner/data/ScanDatabase.kt").read_text()
    query = re.search(r'@Query\("""(SELECT \* FROM scanned_items.*?)"""\)\s*'
                      r'fun observeHistoryPage', source, re.S).group(1)
    schema = json.loads((app / "schemas/in.offline.retailscanner.data.ScanDatabase/1.json").read_text())
    assert schema["database"]["version"] == 1
    table = schema["database"]["entities"][0]
    with sqlite3.connect(":memory:") as database:
        database.row_factory = sqlite3.Row
        database.execute(table["createSql"].replace("${TABLE_NAME}", table["tableName"]))
        records = [(f"id-{i:04}", i // 4, "AI", "grapes", 95., "{}", None) for i in range(257)]
        database.executemany("INSERT INTO scanned_items VALUES (?,?,?,?,?,?,?)", records)

        def page(cursor, limit=101):
            return database.execute(query, {"beforeTimestamp": cursor[0] if cursor else None,
                                           "beforeId": cursor[1] if cursor else None,
                                           "limit": limit}).fetchall()

        cursor = None
        visited = []
        while True:
            fetched = page(cursor)
            visible = fetched[:100]
            visited.extend(row["id"] for row in visible)
            if len(fetched) <= 100:
                break
            cursor = visible[-1]["timestamp"], visible[-1]["id"]
        assert visited == [row[0] for row in reversed(records)]
        assert len(visited) == len(set(visited)) == 257
        newest = page(None)
        cursor = newest[99]["timestamp"], newest[99]["id"]
        older = page(cursor)
        database.execute("INSERT INTO scanned_items VALUES ('new',999,'BARCODE','001234',100,'{}',NULL)")
        database.execute("UPDATE scanned_items SET delivered_at=1000 WHERE id=?", (older[0]["id"],))
        updated = page(cursor)
        assert [r["id"] for r in updated] == [r["id"] for r in older]
        assert updated[0]["delivered_at"] == 1000
        assert database.execute("SELECT COUNT(*) FROM scanned_items").fetchone()[0] == 258
        assert page((0, "id-0000")) == []
    print("History SQL check passed: all pages, timestamp ties, concurrent insert, ACK update and empty end page.")


if __name__ == "__main__":
    main()
