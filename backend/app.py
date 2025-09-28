from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd, numpy as np, pickle, os
from sklearn.metrics.pairwise import cosine_similarity
import csv

app = FastAPI(title="Recommender Demo API")

# ===== CORS FIX =====
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow all origins for testing
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===== Paths =====
BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "data")
PRODUCTS_CSV = os.path.join(DATA_PATH, "products.csv")
RATINGS_CSV = os.path.join(DATA_PATH, "ratings.csv")
ITEM_EMB = os.path.join(BASE_DIR, "artifacts", "item_embeddings.pkl")
INDEX = os.path.join(BASE_DIR, "artifacts", "product_index.pkl")

# ===== Load Data =====
products_df = pd.read_csv(PRODUCTS_CSV)
with open(ITEM_EMB, 'rb') as f:
    item_embeddings = pickle.load(f)
with open(INDEX, 'rb') as f:
    index_data = pickle.load(f)

product_ids = index_data['product_ids']
product_index = index_data['product_index']

# Precompute similarity matrix
item_sim = cosine_similarity(item_embeddings)

# ===== Models =====
class Feedback(BaseModel):
    user_id: str
    product_id: str
    rating: float = 1.0

# ===== Routes =====
@app.get("/products")
def get_products():
    return products_df.to_dict(orient="records")

@app.get("/recommendations")
def get_recommendations(user_id: str, k: int = 10):
    ratings = pd.read_csv(RATINGS_CSV)
    user_hist = ratings[ratings['user_id'] == user_id]['product_id'].unique().tolist()

    if not user_hist:
        # Cold start: popular products
        recs = ratings['product_id'].value_counts().index.tolist()[:k]
    else:
        idxs = [product_index[p] for p in user_hist if p in product_index]
        if not idxs:
            recs = ratings['product_id'].value_counts().index.tolist()[:k]
        else:
            avg_sim = item_sim[idxs].mean(axis=0)
            top_idx = np.argsort(-avg_sim)
            recs = []
            for ix in top_idx:
                pid = product_ids[ix]
                if pid not in user_hist:
                    recs.append(pid)
                if len(recs) >= k:
                    break

    rec_products = products_df[products_df['product_id'].isin(recs)].to_dict(orient='records')
    return rec_products

@app.post("/feedback")
def post_feedback(f: Feedback):
    with open(RATINGS_CSV, 'a', newline='') as ff:
        writer = csv.writer(ff)
        writer.writerow([f.user_id, f.product_id, f.rating])
    return {"status":"ok"}
