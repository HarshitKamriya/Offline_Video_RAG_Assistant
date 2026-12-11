import os
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
JOBLIB_DIR = PROJECT_ROOT / "joblibs"
OUTPUT_FILE = PROJECT_ROOT / "embeddings.joblib"

all_dfs = []

for file in os.listdir(JOBLIB_DIR):

    if file.endswith(".joblib"):

        all_dfs.append(
            joblib.load(
                os.path.join(
                    JOBLIB_DIR,
                    file
                )
            )
        )

final_df = pd.concat(
    all_dfs,
    ignore_index=True
)

joblib.dump(
    final_df,
    OUTPUT_FILE
)

print(
    "Successfully rebuilt embeddings.joblib"
)