import json
import os
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from openai import OpenAI

DB_PATH = "chatbot.db"
OUTPUT_PATH = "data/pelunasan_pairs_scored.json"
MAX_WORKERS = 6
CONTEXT_WINDOW = 5

ALLOWED_PHASES = [
    "pembayaran_pelunasan",
    "pembayaran_50_persen_pelunasan",
    "revisi_1",
    "revisi_2",
    "revisi_3",
    "penyambungan_domain_resmi",
    "akses_edit",
    "video_panduan_editor",
    "lainnya",
]


# Function: parse first integer from model output.
def extract_int(raw):
    if not raw:
        return 0
    m = re.search(r"\b([0-9]{1,3})\b", str(raw))
    if not m:
        return 0
    val = int(m.group(1))
    return max(0, min(100, val))


# Function: open SQLite connection.
def get_conn():
    return sqlite3.connect(DB_PATH)


# Function: ensure scoring columns exist in pelunasan_pairs_final.
def ensure_columns(conn):
    cur = conn.cursor()
    cur.execute("PRAGMA table_info(pelunasan_pairs_final)")
    cols = {r[1] for r in cur.fetchall()}

    add_map = {
        "context_json": "TEXT",
        "context_text": "TEXT",
        "context_turns_json": "TEXT",
        "revision_index_hint": "INTEGER",
        "phase_label": "TEXT",
        "phase_reason": "TEXT",
        "phase_confidence": "INTEGER",
        "sentiment_score": "INTEGER",
        "priority_score": "INTEGER",
    }
    for col, typ in add_map.items():
        if col not in cols:
            cur.execute(f"ALTER TABLE pelunasan_pairs_final ADD COLUMN {col} {typ}")
    conn.commit()


# Function: load final pairs from DB.
def load_pairs_df(conn):
    return pd.read_sql_query(
        """
        SELECT id, conversation_id, turn_index, user_message, assistant_message,
               payment_detected, proof_available, payment_type, gate_reason
        FROM pelunasan_pairs_final
        ORDER BY conversation_id, turn_index
        """,
        conn,
    )


# Function: add turn index if not available/invalid.
def add_turn_index(df):
    df = df.copy()
    if "turn_index" not in df.columns or df["turn_index"].isna().any():
        df["turn_index"] = df.groupby("conversation_id").cumcount() + 1
    return df


# Function: build last-N context (text + turns + json list) for each pair row.
def add_context_metadata(df, context_window=5):
    df = df.copy().sort_values(["conversation_id", "turn_index"]).reset_index(drop=True)

    context_json_list = []
    context_text_list = []
    context_turns_list = []

    for _, row in df.iterrows():
        cid = row["conversation_id"]
        t = row["turn_index"]
        prev = df[(df["conversation_id"] == cid) & (df["turn_index"] < t)].tail(context_window)

        ctx_items = [
            f"user: {r['user_message']}\nassistant: {r['assistant_message']}"
            for _, r in prev.iterrows()
        ]
        ctx_turns = prev["turn_index"].tolist()

        context_json_list.append(ctx_items)
        context_text_list.append("\n\n".join(ctx_items))
        context_turns_list.append(ctx_turns)

    df["context"] = context_json_list
    df["context_text"] = context_text_list
    df["context_turns"] = context_turns_list
    return df


# Function: compute revision index hint using explicit literal marker only
# (e.g., "revisi ke-1", "revisi 2"), not generic words like "revisi/perbaiki/ubah".
def add_revision_index_hint(df):
    df = df.copy().sort_values(["conversation_id", "turn_index"]).reset_index(drop=True)
    hints = []

    # Accept only explicit numeric revision markers.
    literal_patterns = [
        re.compile(r"\brevisi\s*ke\s*[-:]?\s*([1-3])\b", re.I),
        re.compile(r"\brevisi\s*[-:]?\s*([1-3])\b", re.I),
    ]

    for _, group in df.groupby("conversation_id", sort=False):
        current_hint = 0
        for _, row in group.iterrows():
            text = f"{row.get('user_message', '')} {row.get('assistant_message', '')}".lower()
            explicit_value = None

            for pat in literal_patterns:
                m = pat.search(text)
                if m:
                    explicit_value = int(m.group(1))
                    break

            # Update only when explicit numeric marker is found.
            if explicit_value is not None:
                current_hint = max(1, min(3, explicit_value))

            # Carry latest known explicit hint forward to next turns.
            hints.append(current_hint)

    df["revision_index_hint"] = hints
    return df


# Function: init OpenAI client from environment.
def get_openai_client():
    return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# Function: classify pelunasan phase using prompt-based OpenAI classification.
def classify_phase_gpt(client, user_text, assistant_text, context_text, revision_hint):
    prompt = f"""
Anda adalah sistem klasifikasi fase percakapan untuk layanan pelunasan website.

CONTEXT (maks 5 chat sebelumnya):
{context_text}

CHAT SAAT INI:
USER: \"\"\"{user_text}\"\"\"
ASSISTANT: \"\"\"{assistant_text}\"\"\"

HINT revisi_index (0 artinya belum ada revisi): {revision_hint}

Pilih SATU phase_label dari daftar:
- pembayaran_pelunasan
- pembayaran_50_persen_pelunasan
- revisi_1
- revisi_2
- revisi_3
- penyambungan_domain_resmi
- akses_edit
- video_panduan_editor
- lainnya

Aturan:
- Jika topik utama pembayaran sisa / pelunasan -> pembayaran_pelunasan
- Jika topik utama pembayaran setengah / 50% -> pembayaran_50_persen_pelunasan
- Jika topik utama revisi, pilih revisi_1/revisi_2/revisi_3 mengikuti hint dan konteks
- Jika topik utama sambung domain resmi -> penyambungan_domain_resmi
- Jika topik utama minta/beri akses edit -> akses_edit
- Jika topik utama video panduan editor -> video_panduan_editor
- Jika tidak jelas -> lainnya

Jawaban HARUS format ini:
phase_label: <label>
phase_confidence: <0-100>
phase_reason: <singkat>
"""

    res = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    ).choices[0].message.content.strip()

    label = "lainnya"
    conf = 0
    reason = ""
    for line in res.split("\n"):
        s = line.strip()
        low = s.lower()
        if low.startswith("phase_label:"):
            label = s.split(":", 1)[1].strip().lower()
        elif low.startswith("phase_confidence:"):
            conf = extract_int(s)
        elif low.startswith("phase_reason:"):
            reason = s.split(":", 1)[1].strip()

    if label not in ALLOWED_PHASES:
        label = "lainnya"
    return label, conf, reason


# Function: score sentiment 0-100 using prompt-based OpenAI analysis.
def analyze_sentiment(client, user_text, context_text):
    prompt = f"""
Anda adalah sistem analisis sentiment untuk chat layanan website.
Gunakan context dan pesan user saat ini.

Context:
{context_text}

User:
\"\"\"{user_text}\"\"\"

Skor 0-100:
- 0-20 sangat negatif
- 21-40 negatif
- 41-60 netral
- 61-80 positif
- 81-100 sangat positif

Jawab hanya angka 0-100.
"""
    response = client.responses.create(model="gpt-4.1-mini", input=prompt)
    return extract_int(response.output_text.strip())


# Function: score priority 0-100 from phase/sentiment/pembayaran evidence.
def compute_priority(client, phase_label, sentiment_score, payment_detected, proof_available, user_text, context_text):
    prompt = f"""
Anda adalah sistem PRIORITY SCORE untuk operasional pelunasan website.

Input:
- phase_label: {phase_label}
- sentiment_score: {sentiment_score}
- payment_detected: {payment_detected}
- proof_available: {proof_available}
- user_text: {user_text}
- context: {context_text}

Aturan ringkas:
- Topik pembayaran + bukti bayar -> prioritas tinggi
- Topik revisi -> menengah-tinggi
- Topik akses/panduan -> menengah
- Lainnya -> rendah-menengah

Jawab hanya angka 0-100.
"""
    response = client.responses.create(model="gpt-4.1-mini", input=prompt)
    return extract_int(response.output_text.strip())


# Function: process one row end-to-end (classification + scoring).
def process_row(client, idx, row):
    try:
        context_text = row.get("context_text", "")
        user_text = row.get("user_message", "")
        assistant_text = row.get("assistant_message", "")
        revision_hint = int(row.get("revision_index_hint", 0))

        phase_label, phase_conf, phase_reason = classify_phase_gpt(
            client=client,
            user_text=user_text,
            assistant_text=assistant_text,
            context_text=context_text,
            revision_hint=revision_hint,
        )
        sentiment = analyze_sentiment(client, user_text, context_text)
        priority = compute_priority(
            client=client,
            phase_label=phase_label,
            sentiment_score=sentiment,
            payment_detected=int(row.get("payment_detected", 0)),
            proof_available=int(row.get("proof_available", 0)),
            user_text=user_text,
            context_text=context_text,
        )

        return {
            "index": idx,
            "phase_label": phase_label,
            "phase_confidence": phase_conf,
            "phase_reason": phase_reason,
            "sentiment_score": sentiment,
            "priority_score": priority,
        }
    except Exception as e:
        return {
            "index": idx,
            "phase_label": "lainnya",
            "phase_confidence": 0,
            "phase_reason": f"error: {e}",
            "sentiment_score": 0,
            "priority_score": 0,
        }


# Function: update scored fields back into pelunasan_pairs_final table.
def write_back_to_db(conn, df):
    cur = conn.cursor()
    rows = [
        (
            json.dumps(r["context"], ensure_ascii=False),
            r["context_text"],
            json.dumps(r["context_turns"], ensure_ascii=False),
            int(r["revision_index_hint"]),
            r["phase_label"],
            r["phase_reason"],
            int(r["phase_confidence"]),
            int(r["sentiment_score"]),
            int(r["priority_score"]),
            int(r["id"]),
        )
        for _, r in df.iterrows()
    ]
    cur.executemany(
        """
        UPDATE pelunasan_pairs_final
        SET context_json = ?,
            context_text = ?,
            context_turns_json = ?,
            revision_index_hint = ?,
            phase_label = ?,
            phase_reason = ?,
            phase_confidence = ?,
            sentiment_score = ?,
            priority_score = ?
        WHERE id = ?
        """,
        rows,
    )
    conn.commit()


# Function: run full scoring + classification pipeline.
def main():
    conn = get_conn()
    ensure_columns(conn)
    df = load_pairs_df(conn)
    if df.empty:
        conn.close()
        print("[WARN] pelunasan_pairs_final is empty. Run run_pipeline_dp_gate.py first.")
        return

    print(f"[LOAD] Loaded pairs: {len(df)}")
    df = add_turn_index(df)
    df = add_context_metadata(df, context_window=CONTEXT_WINDOW)
    df = add_revision_index_hint(df)

    client = get_openai_client()
    results = []
    print(f"[THREAD] Scoring/classifying with max_workers={MAX_WORKERS}")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(process_row, client, idx, row) for idx, row in df.iterrows()]
        for future in as_completed(futures):
            results.append(future.result())

    result_df = pd.DataFrame(results).set_index("index").sort_index()
    df["phase_label"] = result_df["phase_label"]
    df["phase_confidence"] = result_df["phase_confidence"]
    df["phase_reason"] = result_df["phase_reason"]
    df["sentiment_score"] = result_df["sentiment_score"]
    df["priority_score"] = result_df["priority_score"]

    write_back_to_db(conn, df)
    conn.close()

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(df.to_dict(orient="records"), f, ensure_ascii=False, indent=2)

    print("[OK] DB updated: pelunasan_pairs_final (context + phase + scores)")
    print(f"[OK] JSON saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
