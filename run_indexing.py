import pandas as pd
import sys
import json
from ingestion import create_index

from logger import get_logger

logger = get_logger(__name__)

if __name__ == "__main__":
    file_path = sys.argv[1]
    status_file = "data/indexing_status.json"

    with open(status_file, "w") as f:
        json.dump({"status": "indexing", "file_path": file_path}, f)

    try:
        df = pd.read_csv(file_path)
        create_index(df)
        with open(status_file, "w") as f:
            json.dump({"status": "completed", "file_path": file_path}, f)
    except Exception as e:
        logger.error(f"Indexing failed: {e}")
        with open(status_file, "w") as f:
            json.dump({"status": "failed", "error": str(e)}, f)
