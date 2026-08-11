import json
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_FILE = BASE_DIR / "data" / "patient_records.json"


def load_records():
    if not DATA_FILE.exists():
        return []
    try:
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def save_record(record: dict):
    print("SAVE_RECORD CALLED")
    print("Saving to:", DATA_FILE)

    records = load_records()
    record["created_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    records.insert(0, record)

    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    print("Record saved successfully")


def clear_records():
    if DATA_FILE.exists():
        DATA_FILE.unlink()