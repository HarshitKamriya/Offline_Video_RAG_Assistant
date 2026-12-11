import joblib

data = joblib.load(
    "../embeddings.joblib"
)

print(type(data))