import sqlite3

DB_PATH = "chatbot.db"

# ============================================================
# CREATE TABLE
# ============================================================
def init_db():
    """
    Initialize a clean, minimal database:
    only one business table is used by the new pipeline.
    """
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS pelunasan_pairs_final (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id INTEGER NOT NULL,
            conversation_order INTEGER NOT NULL,
            turn_index INTEGER NOT NULL,
            user_message TEXT NOT NULL,
            assistant_message TEXT NOT NULL,
            media_urls_json TEXT,
            payment_detected INTEGER NOT NULL DEFAULT 0,
            payment_type TEXT DEFAULT 'none',
            proof_available INTEGER NOT NULL DEFAULT 0,
            proof_url TEXT,
            proof_payment_value REAL,
            proof_reason TEXT,
            gate_row INTEGER,
            gate_message TEXT,
            gate_reason TEXT,
            source_note TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_pelunasan_conv_turn ON pelunasan_pairs_final (conversation_id, turn_index)"
    )

    conn.commit()
    conn.close()
    print("[OK] SQLite initialized with single table: pelunasan_pairs_final")


if __name__ == "__main__":
    init_db()
