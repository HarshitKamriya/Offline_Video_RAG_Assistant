import os
import joblib
import pandas as pd

JOBLIB_DIR = "joblibs"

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
    "embeddings.joblib"
)

print(
    "Successfully rebuilt embeddings.joblib"
)