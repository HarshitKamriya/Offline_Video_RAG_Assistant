from pathlib import Path

import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EMBEDDINGS_FILE = PROJECT_ROOT / "embeddings.joblib"

data = joblib.load(EMBEDDINGS_FILE)

print(type(data))