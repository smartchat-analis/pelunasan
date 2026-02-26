import json
import os
import re
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

RAW_SQL_PATH = "data/clean_dataset.sql"
DB_PATH = "chatbot.db"
MAX_CONVERSATIONS = 1000
CACHE_PATH = "data/receipt_cache_vision.json"
URL_REGEX = re.compile(r"https?://[^\s'\"<>()]+", flags=re.I)

# ============================================================
# LOAD ENV
# ============================================================
def maybe_load_dotenv():
    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=".env")
    except Exception:
        pass

# ============================================================
# INITIALIZE OPENAI CLIENT
# ============================================================
def get_openai_client():
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        return None
    try:
        from openai import OpenAI

        return OpenAI(api_key=key)
    except Exception:
        return None

# ============================================================
# TRANSLATE DUMP SQL TO PYTHON
# ============================================================
def decode_sql_string(v):
    if v is None:
        return None
    s = v.strip()
    if s.upper() == "NULL":
        return None
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        s = s[1:-1]
    s = (
        s.replace("\\\\", "\\")
        .replace("\\'", "'")
        .replace('\\"', '"')
        .replace("\\n", "\n")
        .replace("\\r", "\r")
        .replace("\\t", "\t")
    )
    return s.strip()

# ============================================================
# CLEANING TEXT
# ============================================================
def clean_text(text):
    if not text:
        return ""
    s = str(text)
    s = re.sub(r"<.*?>", " ", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s

# ============================================================
# PARSING INTO 4 ROLES
# ============================================================
def normalize_role(role_value):
    r = (role_value or "").strip().lower()
    if r in ("user", "client"):
        return "user"
    if r in ("assistant", "admin"):
        return "assistant"
    if r == "media":
        return "media"
    if r == "system":
        return "system"
    return "user"

# ============================================================
# PARSE SQL TIMESTAMP
# ============================================================
def parse_datetime_safe(v):
    if not v:
        return None
    try:
        return datetime.strptime(v, "%Y-%m-%d %H:%M:%S")
    except Exception:
        return None

# ============================================================
# SPLIT SQL VALUES TO TUPLES ROWS
# ============================================================
def split_sql_tuples(values_block):
    tuples = []
    buf = []
    depth = 0
    in_string = False
    escape = False
    for ch in values_block:
        if in_string:
            buf.append(ch)
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == "'":
                in_string = False
            continue
        if ch == "'":
            in_string = True
            buf.append(ch)
            continue
        if ch == "(":
            depth += 1
            if depth == 1:
                buf = []
                continue
        if ch == ")":
            depth -= 1
            if depth == 0:
                tuples.append("".join(buf))
                buf = []
                continue
        if depth >= 1:
            buf.append(ch)
    return tuples

# ============================================================
# SPLIT SQL VALUES TO TUPLES COLUMNS
# ============================================================
def split_sql_fields(tuple_text):
    fields = []
    buf = []
    in_string = False
    escape = False
    for ch in tuple_text:
        if in_string:
            buf.append(ch)
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == "'":
                in_string = False
            continue
        if ch == "'":
            in_string = True
            buf.append(ch)
            continue
        if ch == ",":
            fields.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    fields.append("".join(buf).strip())
    return fields

# ============================================================
# SQL VALUES TO ROQ PYTHON LISTS
# ============================================================
def parse_chats_from_sql(sql_text):
    pattern = re.compile(
        r"INSERT INTO\s+`?chats`?\s*\((.*?)\)\s*VALUES\s*(.*?);",
        flags=re.I | re.S,
    )
    parsed = []
    for m in pattern.finditer(sql_text):
        columns = [c.strip().strip("`") for c in m.group(1).split(",")]
        for tuple_text in split_sql_tuples(m.group(2)):
            vals = split_sql_fields(tuple_text)
            if len(vals) != len(columns):
                continue
            parsed.append({col: decode_sql_string(val) for col, val in zip(columns, vals)})
    return parsed

# ============================================================
# DETECT MEDIA ROWS
# ============================================================
def is_media_row(row):
    role_raw = (row.get("role") or "").strip().lower()
    if role_raw == "media":
        return True
    msg_type = (row.get("type") or "").strip().lower()
    if msg_type in {"image", "img", "photo", "picture"}:
        return True
    if row.get("url_foto"):
        return True
    chat = (row.get("chat") or "").lower()
    return bool(re.search(r"\b(image|foto|gambar|jpg|jpeg|png|webp)\b", chat))

# ============================================================
# STRICT PROMPT FOR RECEIPT IMAGE VALIDATION
# ============================================================
def strict_prompt():
    return (
        "You are a highly strict and structure-aware financial image validator.\n"
        "Your job is ONLY to identify real payment receipts or genuine money transfer proofs.\n"
        "================================================================================\n"
        "REJECT the image (is_receipt=false) if it is:\n"
        "- any advertisement, promotion, poster, banner, marketing design\n"
        "- images showing big numbers like '4 JT', '5.000.000', '50%', etc. without transaction context\n"
        "- pictures of people, models, products, or call center numbers\n"
        "- screenshots of websites, catalogs, WhatsApp chats, or social media posts\n"
        "- edited images, aesthetic graphics, or anything with handwriting\n"
        "================================================================================\n"
        "================================================================================\n"
        "ONLY classify an image as a REAL receipt if BOTH conditions are satisfied:\n"
        "(1) TEXT-BASED RECEIPT ELEMENTS (should appear clearly):\n"
        "    - sender or payer information (name/ID/phone)\n"
        "    - receiver or merchant name\n"
        "    - bank/platform (BCA, BRI, Mandiri, QRIS, Dana, OVO, ShopeePay, Seabank, etc.)\n"
        "    - transaction date and time\n"
        "    - reference number / transaction ID / authorization code\n"
        "    - transaction amount (Total / Amount Paid / Jumlah / Nominal)\n"
        "    - payment method (transfer, QRIS, VA, debit, mobile banking)\n"
        "If multiple of these are missing -> NOT a receipt.\n"
        "(2) STRUCTURAL VISUAL FEATURES (detect at least TWO):\n"
        "    - printed/machine-generated font (NOT handwritten)\n"
        "    - structured receipt layout (header area, aligned rows, spacing)\n"
        "    - merchant/bank logo in a header position\n"
        "    - QR code or barcode block\n"
        "    - consistent banking-app UI elements (uniform typography, aligned sections)\n"
        "If structural features do NOT resemble real receipts -> NOT a receipt.\n"
        "================================================================================\n"
        "ADDITIONAL RULES:\n"
        "- Fake receipts or manually designed templates must be rejected.\n"
        "- A photo containing only a large number must be rejected.\n"
        "- If uncertain, always classify as NOT a receipt.\n"
        "RETURN RULE:\n"
        "Return is_receipt=true ONLY when BOTH textual and structural criteria match real receipts.\n"
        "Otherwise ALWAYS return is_receipt=false and payment_value=null.\n"
        "Extract only the actual total amount paid by the customer (exclude admin fees if visible)."
    )

# ============================================================
# UTILITIES FOR BUILDING FINAL PAIRS
# ============================================================
def tool_schema():
    return [
        {
            "type": "function",
            "function": {
                "name": "receipt_decision",
                "description": "Strict receipt decision",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "is_receipt": {"type": "boolean"},
                        "payment_value": {"type": ["number", "null"]},
                        "reason": {"type": "string"},
                    },
                    "required": ["is_receipt", "payment_value", "reason"],
                    "additionalProperties": False,
                },
            },
        }
    ]

# ============================================================
# DETECT RECEIPT FROM ONE MEDIA URL (WITH CACHE + RETRY)
# ============================================================
def detect_receipt_url(client, url, cache):
    if not url:
        return {"is_receipt": False, "payment_value": None, "reason": "empty url"}
    if url in cache:
        return cache[url]
    if client is None:
        res = {"is_receipt": False, "payment_value": None, "reason": "no api key"}
        cache[url] = res
        return res

    encoded_url = quote(url.strip(), safe=":/?&=#.%")
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=os.getenv("PAYMENT_VISION_MODEL", "gpt-4o-mini"),
                messages=[
                    {"role": "system", "content": strict_prompt()},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Analyze this payment receipt image."},
                            {"type": "image_url", "image_url": {"url": encoded_url}},
                        ],
                    },
                ],
                tools=tool_schema(),
                tool_choice="auto",
                temperature=0,
            )
            msg = resp.choices[0].message
            tool_calls = getattr(msg, "tool_calls", None)
            if not tool_calls:
                res = {"is_receipt": False, "payment_value": None, "reason": "no tool output"}
                cache[url] = res
                return res
            parsed = json.loads(tool_calls[0].function.arguments)
            res = {
                "is_receipt": bool(parsed.get("is_receipt")),
                "payment_value": parsed.get("payment_value"),
                "reason": str(parsed.get("reason", "")),
            }
            cache[url] = res
            return res
        except Exception:
            if attempt == 2:
                res = {"is_receipt": False, "payment_value": None, "reason": "api error"}
                cache[url] = res
                return res
            time.sleep(1)

# ============================================================
# SELECT CONVERSATION IDS TO PROCESS
# ============================================================
def get_processed_conversation_ids(cleaned_rows, max_conversations):
    selected = []
    seen = set()
    for r in cleaned_rows:
        cid = r["conversation_id"]
        if cid not in seen:
            seen.add(cid)
            selected.append(cid)
            if len(selected) >= max_conversations:
                break
    return selected

# ============================================================
# PRINT PROCESSED CONVERSATION IDS
# ============================================================
def print_processed_conversation_info(selected_ids):
    print(f"[OK] Conversation IDs processed ({len(selected_ids)}): {selected_ids}")

# ============================================================
# LOAD IF SAME URL WAS PREVIOUSLY DETECTED AS RECEIPT (TO AVOID REPEATED API CALLS)
# ============================================================
def load_cache_from_file(path):
    p = Path(path)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}

# ============================================================
# SAVE IF SAME URL WAS PREVIOUSLY DETECTED AS RECEIPT (TO AVOID REPEATED API CALLS)
# ============================================================
def save_cache_to_file(path, cache):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")

# ============================================================
# WHO MEDIA ROLE BASED ON PREVIOUS NON-MEDIA ROLE IN SAME CONVERSATION
# ============================================================
def infer_media_sender_roles(conv_rows):
    last_non_media_role = None
    sender_by_row = {}
    for r in conv_rows:
        row_num = r["row_num_in_conversation"]
        if r["role"] in ("user", "assistant"):
            last_non_media_role = r["role"]
        if r["role"] == "media" or int(r["is_media"]) == 1:
            sender_by_row[row_num] = last_non_media_role or "unknown"
    return sender_by_row

# ============================================================
# COLLECT URLS FROM ONE ROW (MEDIA FIELD + RAW CHAT)
# ============================================================
def collect_urls_from_row(row):
    urls = []
    if row.get("media_url"):
        urls.append(row["media_url"])
    urls.extend(URL_REGEX.findall(row.get("chat_raw") or ""))
    seen = set()
    return [u for u in urls if u and not (u in seen or seen.add(u))]

# ============================================================
# BUILD PAIRS
# ============================================================
def build_pairs_after_gate(conv_rows, gate_row, receipt_detail_by_row):
    kept = [r for r in conv_rows if r["row_num_in_conversation"] >= gate_row]
    pairs = []
    i = 0
    turn = 1
    while i < len(kept):
        r = kept[i]
        if r["role"] != "user":
            i += 1
            continue
        user_row = r
        media_between = []
        j = i + 1
        assistant_row = None
        while j < len(kept):
            n = kept[j]
            if n["role"] == "media" or int(n["is_media"]) == 1:
                media_between.append(n)
                j += 1
                continue
            if n["role"] == "assistant":
                assistant_row = n
            break
        if assistant_row is None:
            i += 1
            continue

        pair_receipt_rows = [m["row_num_in_conversation"] for m in media_between if m["row_num_in_conversation"] in receipt_detail_by_row]
        proof = receipt_detail_by_row[pair_receipt_rows[0]] if pair_receipt_rows else None
        pairs.append(
            {
                "turn_index": turn,
                "user_message": user_row.get("chat_raw") or user_row.get("chat_clean") or "",
                "assistant_message": assistant_row.get("chat_raw") or assistant_row.get("chat_clean") or "",
                "media_urls_json": json.dumps([m.get("media_url") for m in media_between if m.get("media_url")], ensure_ascii=False),
                "payment_detected": 1 if proof else 0,
                "payment_type": "payment_image_detected" if proof else "none",
                "proof_available": 1 if proof else 0,
                "proof_url": proof["proof_url"] if proof else None,
                "proof_payment_value": proof["proof_payment_value"] if proof else None,
                "proof_reason": proof["proof_reason"] if proof else None,
            }
        )
        turn += 1
        i = j + 1
    return pairs

# ============================================================
# MAIN
# ============================================================
def main():
    maybe_load_dotenv()
    client = get_openai_client()

    sql_text = Path(RAW_SQL_PATH).read_text(encoding="utf-8", errors="ignore")
    raw_rows = parse_chats_from_sql(sql_text)
    print(f"[LOAD] Raw chats rows parsed: {len(raw_rows)}")

    cleaned = []
    for row in raw_rows:
        ts = parse_datetime_safe(row.get("created_at")) or parse_datetime_safe(row.get("updated_at"))
        if not ts:
            continue
        try:
            cid = int(row.get("conversation_id"))
        except Exception:
            continue
        role = normalize_role(row.get("role"))
        if role == "system":
            continue
        media_flag = 1 if is_media_row(row) else 0
        if media_flag:
            role = "media"
        chat_raw = row.get("chat") or row.get("caption") or ""
        chat_clean = clean_text(chat_raw)
        urls = URL_REGEX.findall(chat_raw)
        media_url = (row.get("url_foto") or row.get("wa_registered_url") or (urls[0] if urls else "")).strip()
        cleaned.append(
            {
                "conversation_id": cid,
                "chat_id": int(row["id"]) if str(row.get("id", "")).isdigit() else None,
                "created_at": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "role": role,
                "is_media": media_flag,
                "media_url": media_url,
                "chat_raw": chat_raw,
                "chat_clean": chat_clean,
            }
        )
    cleaned.sort(key=lambda x: (x["conversation_id"], x["created_at"], x["chat_id"] or 0))

    selected = get_processed_conversation_ids(cleaned, MAX_CONVERSATIONS)
    print_processed_conversation_info(selected)
    selected_set = set(selected)
    subset = [r for r in cleaned if r["conversation_id"] in selected_set]

    by_conv = {}
    for r in subset:
        by_conv.setdefault(r["conversation_id"], []).append(r)

    receipt_cache = load_cache_from_file(CACHE_PATH)
    inserts = []
    conversation_with_dp_gate = 0
    receipt_positive_total = 0

    for conv_order, cid in enumerate(selected, start=1):
        conv_rows = by_conv.get(cid, [])
        if not conv_rows:
            continue
        for idx, rr in enumerate(conv_rows, start=1):
            rr["row_num_in_conversation"] = idx

        sender_by_row = infer_media_sender_roles(conv_rows)
        receipt_detail_by_row = {}

        # Gate rule: first payment receipt image sent by user.
        first_user_receipt_row = None
        first_user_receipt_url = None

        for rr in conv_rows:
            if not (rr["role"] == "media" or int(rr["is_media"]) == 1):
                continue
            row_num = rr["row_num_in_conversation"]
            if sender_by_row.get(row_num) != "user":
                continue

            urls = collect_urls_from_row(rr)
            for url in urls:
                verdict = detect_receipt_url(client, url, receipt_cache)
                if verdict["is_receipt"]:
                    receipt_positive_total += 1
                    receipt_detail_by_row[row_num] = {
                        "proof_url": url,
                        "proof_payment_value": verdict.get("payment_value"),
                        "proof_reason": verdict.get("reason"),
                    }
                    if first_user_receipt_row is None:
                        first_user_receipt_row = row_num
                        first_user_receipt_url = url
                    break

        if first_user_receipt_row is None:
            continue

        conversation_with_dp_gate += 1
        gate_row = first_user_receipt_row
        gate_reason = "first_user_receipt_image_as_dp_gate"
        gate_message = first_user_receipt_url or ""

        pairs = build_pairs_after_gate(conv_rows, gate_row, receipt_detail_by_row)
        for p in pairs:
            inserts.append(
                (
                    cid,
                    conv_order,
                    p["turn_index"],
                    p["user_message"],
                    p["assistant_message"],
                    p["media_urls_json"],
                    p["payment_detected"],
                    p["payment_type"],
                    p["proof_available"],
                    p["proof_url"],
                    p["proof_payment_value"],
                    p["proof_reason"],
                    gate_row,
                    gate_message,
                    gate_reason,
                    f"dp_gate_row={first_user_receipt_row}",
                )
            )

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("PRAGMA table_info(pelunasan_pairs_final)")
    cols = {r[1] for r in cur.fetchall()}
    if "gate_message" not in cols:
        cur.execute("ALTER TABLE pelunasan_pairs_final ADD COLUMN gate_message TEXT")

    cur.execute("DELETE FROM pelunasan_pairs_final")
    cur.executemany(
        """
        INSERT INTO pelunasan_pairs_final (
            conversation_id, conversation_order, turn_index, user_message, assistant_message,
            media_urls_json, payment_detected, payment_type, proof_available, proof_url,
            proof_payment_value, proof_reason, gate_row, gate_message, gate_reason, source_note
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        inserts,
    )
    conn.commit()
    conn.close()
    save_cache_to_file(CACHE_PATH, receipt_cache)

    print(f"[OK] Conversations with DP gate: {conversation_with_dp_gate}")
    print(f"[OK] Receipt-positive media found: {receipt_positive_total}")
    print(f"[OK] Final pairs inserted: {len(inserts)}")
    print("[OK] Final table: pelunasan_pairs_final")
    if client is None:
        print("[WARN] OPENAI_API_KEY missing. Image receipt detection disabled.")


if __name__ == "__main__":
    main()
