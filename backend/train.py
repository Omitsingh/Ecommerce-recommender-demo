
# train.py — regenerate item embeddings from data (optional)
import pandas as pd, pickle, os
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
import numpy as np

BASE = os.path.dirname(__file__)
PRODUCTS_CSV = os.path.join(BASE, "data", "products.csv")
RATINGS_CSV = os.path.join(BASE, "data", "ratings.csv")
ART_ITEM = os.path.join(BASE, "artifacts", "item_embeddings.pkl")
ART_INDEX = os.path.join(BASE, "artifacts", "product_index.pkl")

products = pd.read_csv(PRODUCTS_CSV)
ratings = pd.read_csv(RATINGS_CSV)

users = ratings['user_id'].unique().tolist()
products_list = products['product_id'].unique().tolist()

user_map = {u:i for i,u in enumerate(users)}
product_map = {p:i for i,p in enumerate(products_list)}

rows = ratings['user_id'].map(user_map).values
cols = ratings['product_id'].map(product_map).values
vals = ratings['rating'].values if 'rating' in ratings.columns else np.ones(len(ratings))

matrix = csr_matrix((vals, (rows, cols)), shape=(len(users), len(products_list)))

n_components = min(50, matrix.shape[1]-1) if matrix.shape[1] > 1 else 1
svd = TruncatedSVD(n_components=n_components, random_state=42)
item_embeddings = svd.fit_transform(matrix.T)

with open(ART_ITEM, 'wb') as f:
    pickle.dump(item_embeddings, f)
with open(ART_INDEX, 'wb') as f:
    pickle.dump({'product_ids': products_list, 'product_index': product_map}, f)

print("Retrained and saved artifacts.")
