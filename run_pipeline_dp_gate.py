import os
import subprocess
import sys

DB_PATH = "chatbot.db"

STEPS = [
    ["python", "db_init.py"],
    ["python", "build_pelunasan_pairs_final.py"],
]


def main():
    # User asked for clean reset; remove old DB so table list is not confusing.
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
        print(f"[OK] Removed old DB: {DB_PATH}")

    for cmd in STEPS:
        print(f"\n[RUN] {' '.join(cmd)}")
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(f"[ERROR] Step failed: {' '.join(cmd)}")
            sys.exit(result.returncode)

    print("\n[OK] Pipeline finished. Only one business table is used: pelunasan_pairs_final")


if __name__ == "__main__":
    main()
