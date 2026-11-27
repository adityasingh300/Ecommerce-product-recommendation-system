# 🛒 ElectroRec AI — E-Commerce Product Recommendation System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white"/>
  <img src="https://img.shields.io/badge/SciPy_SVD-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-brightgreen?style=for-the-badge"/>
</p>

<p align="center">
  <strong>ElectroRec AI</strong> is an end-to-end e-commerce product recommendation engine and interactive Streamlit analytics workbench. It implements <strong>Rank-Based Popularity</strong> (Cold-Start), <strong>User-Based Cosine Collaborative Filtering</strong>, <strong>Model-Based Sparse SVD Matrix Factorization</strong>, and a <strong>Cold-Start-Aware Hybrid Router</strong>, complete with offline RMSE/MAE/Precision@K/Recall@K evaluation and companion Jupyter notebooks.
</p>

---

## 🏗️ Recommendation Architecture

```mermaid
flowchart LR
    A[Amazon Electronics Ratings CSV / Synthetic Generator] --> B[Active User & Product Filtering]
    B --> C{User History >= 3?}
    C -- No (Cold-Start) --> D[Bayesian Rank-Based Popularity]
    C -- Yes (Active User) --> E[User-Based Cosine CF]
    C -- Yes (Active User) --> F[Sparse SVD Matrix Factorization]
    E --> G[Hybrid Score Blender]
    F --> G
    D --> H[Top-N Ranked Products + Metadata]
    G --> H
```

---

## ✨ Key Features

- **1. Rank-Based Popularity (Cold-Start Safe):** Computes Bayesian/IMDB weighted ratings and interaction counts (`min_interactions`) to recommend high-confidence products to new shoppers (see [ColdStartProblem.md](ColdStartProblem.md)).
- **2. User-Based Similarity Collaborative Filtering:** Builds a user-item rating matrix, computes pairwise cosine similarity between shoppers, and predicts unseen item ratings using similarity-weighted neighbor aggregation.
- **3. Model-Based Sparse SVD (`scipy.sparse.linalg.svds`):** Performs user-mean-centered sparse matrix factorization across configurable latent dimensions `k`, reconstructing ratings clipped to `[1.0, 5.0]` with `RMSE` and `MAE` evaluation.
- **4. Cold-Start-Aware Hybrid Router:** Automatically routes cold-start users to Rank-Based recommendations and blends User-Based CF + SVD predictions for returning shoppers, evaluated via `Precision@K` and `Recall@K`.
- **Interactive Streamlit & Plotly Workbench (`app.py`):** Side-by-side comparison of all 4 recommendation engines, custom CSV upload support, interactive rating/sparsity/popularity charts, and a built-in synthetic Electronics dataset (`data/electronics_ratings.csv`) so the app runs immediately without manual downloads.

---

## 📁 Project Structure

```text
Ecommerce-product-recommendation-system/
├── app.py                                      # Interactive Streamlit + Plotly workbench
├── src/
│   ├── __init__.py
│   ├── data_loader.py                          # Amazon CSV parser, active filtering & synthetic generator
│   └── recommenders.py                         # RankBased, UserBasedCF, SVD, Hybrid & evaluation metrics
├── tests/
│   └── test_recommenders.py                    # Pytest unit, evaluation & Streamlit AppTest suite
├── ECommerce_Product_Recommendation_System.ipynb
├── rank_based_product_recommendation.ipynb
├── User_based_collaborative_filtering.ipynb
├── Model_based_collaborative_filtering.ipynb
├── ColdStartProblem.md                         # Deep dive into Cold-Start mitigation strategies
├── requirements.txt
├── LICENSE                                     # MIT License
└── README.md
```

---

## 💻 Getting Started (Developers)

### Prerequisites

- **Python** `>= 3.11`

### Step 1 — Clone the Repository

```bash
git clone https://github.com/adityasingh300/Ecommerce-product-recommendation-system.git
cd Ecommerce-product-recommendation-system
```

### Step 2 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3 — Run Tests

```bash
pytest -v
```

### Step 4 — Launch the Interactive Workbench

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser. You can explore immediately with the auto-generated Electronics dataset or upload any Amazon-format ratings CSV (`user_id, prod_id, rating, timestamp`).

---

## 👨‍💻 Author

**Aditya Kumar**  
*Full-Stack & AI Software Developer — Building scalable web applications, cross-platform mobile apps, real-time systems, and applied AI / ML solutions.*

- **Core Stack:** Python, PyTorch, scikit-learn, SciPy, Streamlit, TypeScript / JavaScript, Flutter & Dart, Laravel / PHP, React, Node.js, and Recommender / RAG Systems
- **Notable Projects:**
  - **ElectroRec AI (Ecommerce-product-recommendation-system)** — Rank-based, User-CF, SVD & Hybrid recommender workbench
  - **ShopSense AI (Ecommerce-Recommender)** — Multi-modal & hybrid e-commerce recommender with Starlette UI
  - **Chatter** — Real-time multi-channel WebSocket & SQLite chat platform
  - **DocChatAI** — Multi-format Hybrid RAG document intelligence workspace
  - **FormCraft AI** — Full-stack AI-powered form builder with Laravel, React & Gemini
  - **MailFlow** — Cross-platform automated email scheduler in Flutter
- 💼 **LinkedIn:** [linkedin.com/in/aditya-kumar6](https://www.linkedin.com/in/aditya-kumar6/)
- 🐙 **GitHub:** [@adityasingh300](https://github.com/adityasingh300)

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

<p align="center">Made with ❤️ by Aditya Kumar</p>
