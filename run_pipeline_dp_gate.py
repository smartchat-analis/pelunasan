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

    steps = STEPS.copy()
    if os.getenv("RUN_SCORING", "0").strip().lower() in {"1", "true", "yes"}:
        steps.append(["python", "data_prepare4_scoring_classification.py"])

    for cmd in steps:
        print(f"\n[RUN] {' '.join(cmd)}")
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(f"[ERROR] Step failed: {' '.join(cmd)}")
            sys.exit(result.returncode)

    print("\n[OK] Pipeline finished.")


if __name__ == "__main__":
    main()
