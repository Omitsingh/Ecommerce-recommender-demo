🛍️ E-commerce Product Recommender Demo

A complete E-commerce Product Recommendation System built with FastAPI, Machine Learning (SVD), and a clean HTML/JS frontend.

This project demonstrates how to build an end-to-end recommendation system — from data preprocessing and model training to backend API deployment and frontend integration.

🌟 Project Overview

This demo recommends products to users based on their purchase or rating history.
When a user has no prior data (cold start), it automatically suggests popular products.

The system includes:

A FastAPI backend serving product and recommendation APIs

A machine learning model (using Truncated SVD for item embeddings)

A browser-based frontend that displays recommendations and products visually

🎯 Key Features

✅ Personalized Recommendations — Suggests similar or relevant products for each user
✅ Cold Start Support — Shows top popular products for new users
✅ Interactive Frontend — Modern UI with product images, titles, and categories
✅ Feedback System — Users can submit feedback to improve model performance
✅ Retrainable Model — Regenerate embeddings anytime using your dataset

🧠 How It Works

Data Preparation
   Two main CSV files are used:
   products.csv: contains product details (title, category, price, image)
   ratings.csv: contains user–product ratings

Model Training (train.py)
   Ratings are converted into a user-item matrix.
   Truncated SVD reduces dimensionality and creates item embeddings.
   Artifacts (embeddings and index mapping) are saved for use by the backend.

Backend API (main.py)
   FastAPI loads embeddings and computes cosine similarity between products.
   Provides endpoints for fetching products, recommendations, and submitting feedback.

Frontend (index.html)
   Calls the FastAPI endpoints using JavaScript (Fetch API).
   Displays product cards and recommendation lists dynamically.

⚙️ Tech Stack (Simple Explanation)
  Backend: Built using FastAPI and Uvicorn — handles all API requests like showing products and giving recommendations.
  Machine Learning: Uses scikit-learn, NumPy, and Pandas to find similar products and generate recommendations.
  Frontend: Made with HTML, CSS, and JavaScript — shows the products and recommendations in a web page.
  Data Storage: Uses CSV files (products.csv and ratings.csv) to store product data and user ratings.
  Deployment: Runs locally on your system using Uvicorn, and can also be hosted on a server later.

📁 Project Structure
recommender-demo/
│
├── main.py                 # FastAPI backend API
├── train.py                # Script to train model and generate embeddings
│
├── data/
│   ├── products.csv        # Product catalog
│   └── ratings.csv         # User ratings
│
├── artifacts/
│   ├── item_embeddings.pkl # Saved item embeddings
│   └── product_index.pkl   # Product index mapping
│
├── static/
│   └── index.html          # Frontend UI
│
├── requirements.txt        # Python dependencies
└── README.md
