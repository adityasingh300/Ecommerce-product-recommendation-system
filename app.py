"""Interactive E-Commerce Product Recommendation Workbench (Streamlit + Plotly)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_loader import (
    filter_active_interactions,
    load_or_create_default_dataset,
    load_ratings_csv,
    summarize_dataset,
)
from src.recommenders import (
    HybridRecommender,
    attach_product_metadata,
    evaluate_precision_recall_at_k,
)

st.set_page_config(
    page_title="ElectroRec AI | Product Recommendation Suite",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background: radial-gradient(circle at 12% 10%, rgba(56, 189, 248, 0.08), transparent 36%),
                    radial-gradient(circle at 88% 18%, rgba(168, 85, 247, 0.08), transparent 34%),
                    #0B1120;
    }
    .hero-box {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.88), rgba(15, 23, 42, 0.94));
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 16px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
    }
    .kpi-card {
        background: rgba(17, 24, 39, 0.82);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 0.85rem 1rem;
    }
    .kpi-label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
    }
    .kpi-value {
        font-size: 1.3rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-top: 0.15rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def build_engine(df_key: tuple[int, int, int], ratings_df: pd.DataFrame, n_factors: int) -> HybridRecommender:
    return HybridRecommender(ratings_df, n_factors=n_factors)


def main() -> None:
    st.markdown(
        """
        <div class="hero-box">
            <h2 style="margin:0 0 0.35rem 0; color:#F8FAFC;">🛒 ElectroRec AI — E-Commerce Product Recommendation Suite</h2>
            <p style="margin:0; color:#94A3B8;">
                Compare Rank-Based Popularity, User-Based Cosine Collaborative Filtering, Sparse SVD Matrix Factorization,
                and Cold-Start Hybrid Routing on Amazon Electronics Ratings data.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Configuration")
        uploaded = st.file_uploader(
            "Upload Custom Ratings CSV (user_id, prod_id, rating)",
            type=["csv"],
        )
        if uploaded is not None:
            try:
                raw_df = load_ratings_csv(uploaded.getvalue())
                st.success(f"Loaded {len(raw_df):,} ratings from {uploaded.name}")
            except Exception as exc:
                st.error(f"CSV error: {exc}")
                raw_df = load_or_create_default_dataset()
        else:
            raw_df = load_or_create_default_dataset()
            st.caption("Using built-in Amazon Electronics synthetic dataset (`data/electronics_ratings.csv`).")

        st.divider()
        min_user_ratings = st.slider("Min Ratings per User", 1, 15, 3, 1)
        min_prod_ratings = st.slider("Min Ratings per Product", 1, 15, 3, 1)
        min_rank_interactions = st.slider("Min Interactions (Rank-Based)", 1, 20, 5, 1)
        n_factors = st.slider("SVD Latent Factors (k)", 2, 35, 16, 1)
        top_n = st.slider("Top-N Recommendations", 3, 15, 5, 1)

        filtered_df = filter_active_interactions(
            raw_df,
            min_user_ratings=min_user_ratings,
            min_product_ratings=min_prod_ratings,
        )
        if filtered_df.empty:
            st.warning("Filters removed all rows — reverting to unfiltered dataset.")
            filtered_df = raw_df

        user_options = ["NEW_COLD_START_USER"] + sorted(filtered_df["user_id"].unique().tolist())
        selected_user = st.selectbox("Target User ID", user_options, index=1 if len(user_options) > 1 else 0)

        st.divider()
        st.caption(
            "Built by **Aditya Kumar** · "
            "[GitHub](https://github.com/adityasingh300) · "
            "[LinkedIn](https://www.linkedin.com/in/aditya-kumar6/)"
        )

    summary = summarize_dataset(filtered_df)
    engine = build_engine((len(filtered_df), summary.num_users, n_factors), filtered_df, n_factors)
    svd_eval = engine.svd_model.evaluate()

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(f"<div class='kpi-card'><div class='kpi-label'>Ratings</div><div class='kpi-value'>{summary.num_ratings:,}</div></div>", unsafe_allow_html=True)
    k2.markdown(f"<div class='kpi-card'><div class='kpi-label'>Active Users</div><div class='kpi-value'>{summary.num_users:,}</div></div>", unsafe_allow_html=True)
    k3.markdown(f"<div class='kpi-card'><div class='kpi-label'>Products</div><div class='kpi-value'>{summary.num_products:,}</div></div>", unsafe_allow_html=True)
    k4.markdown(f"<div class='kpi-card'><div class='kpi-label'>Sparsity</div><div class='kpi-value'>{summary.sparsity_pct:.1f}%</div></div>", unsafe_allow_html=True)
    k5.markdown(f"<div class='kpi-card'><div class='kpi-label'>SVD RMSE</div><div class='kpi-value'>{svd_eval.rmse:.3f}</div></div>", unsafe_allow_html=True)

    st.write("")
    tab_recs, tab_analytics, tab_eval, tab_notebooks = st.tabs(
        [
            "🎯 Recommendations",
            "📊 Dataset Analytics",
            "🧪 Evaluation & Cold-Start",
            "📓 Companion Notebooks",
        ]
    )

    with tab_recs:
        user_history = filtered_df[filtered_df["user_id"] == selected_user].copy()
        if user_history.empty:
            st.info(
                f"`{selected_user}` has no prior ratings (**Cold-Start User**). "
                "Hybrid routing automatically serves Bayesian Rank-Based popular recommendations."
            )
        else:
            st.subheader(f"Observed Interactions for `{selected_user}` ({len(user_history)} items)")
            enriched_hist = attach_product_metadata(user_history.sort_values(by="rating", ascending=False))
            st.dataframe(
                enriched_hist[["prod_id", "product_name", "category", "rating"]],
                use_container_width=True,
                hide_index=True,
            )

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("1. Rank-Based Popularity (Cold-Start Safe)")
            rank_recs = engine.rank_model.recommend(top_n=top_n, min_interactions=min_rank_interactions)
            st.dataframe(
                rank_recs[["prod_id", "product_name", "category", "weighted_score", "avg_rating", "rating_count"]],
                use_container_width=True,
                hide_index=True,
            )

            st.subheader("3. Model-Based SVD Matrix Factorization")
            svd_recs = engine.svd_model.recommend(selected_user, top_n=top_n)
            if svd_recs.empty:
                st.caption("No SVD latent vector for unseen cold-start user.")
            else:
                st.dataframe(
                    svd_recs[["prod_id", "product_name", "category", "score"]],
                    use_container_width=True,
                    hide_index=True,
                )

        with c2:
            st.subheader("2. User-Based Cosine Collaborative Filtering")
            cf_recs = engine.user_cf_model.recommend(selected_user, top_n=top_n)
            if cf_recs.empty:
                st.caption("No peer similarity overlap for cold-start user.")
            else:
                st.dataframe(
                    cf_recs[["prod_id", "product_name", "category", "score", "peer_support"]],
                    use_container_width=True,
                    hide_index=True,
                )
                peers = engine.user_cf_model.similar_users(selected_user, top_k=5)
                if peers:
                    st.caption(
                        "Top similar shoppers: " + ", ".join(f"`{u}` ({s:.2f})" for u, s in peers)
                    )

            st.subheader("4. Hybrid Cold-Start-Aware Router")
            hybrid_recs, route_mode = engine.recommend(selected_user, top_n=top_n)
            st.caption(f"Routing mode: `{route_mode}`")
            cols_to_show = [c for c in ["prod_id", "product_name", "category", "score", "strategy"] if c in hybrid_recs.columns]
            st.dataframe(hybrid_recs[cols_to_show], use_container_width=True, hide_index=True)

    with tab_analytics:
        col_a, col_b = st.columns(2)
        with col_a:
            rating_counts = filtered_df["rating"].value_counts().sort_index().reset_index()
            rating_counts.columns = ["Rating", "Count"]
            fig_r = px.bar(
                rating_counts,
                x="Rating",
                y="Count",
                title="Star Rating Distribution",
                template="plotly_dark",
                color="Count",
                color_continuous_scale="Blues",
            )
            st.plotly_chart(fig_r, use_container_width=True)

        with col_b:
            top_prods = engine.rank_model.recommend(top_n=10, min_interactions=1)
            fig_p = px.bar(
                top_prods,
                x="rating_count",
                y="product_name",
                orientation="h",
                title="Top 10 Most-Rated Products",
                template="plotly_dark",
                color="avg_rating",
                color_continuous_scale="Teal",
            )
            fig_p.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_p, use_container_width=True)

        user_activity = filtered_df["user_id"].value_counts().reset_index()
        user_activity.columns = ["user_id", "interactions"]
        fig_u = px.histogram(
            user_activity,
            x="interactions",
            nbins=15,
            title="User Interaction Count Distribution",
            template="plotly_dark",
        )
        st.plotly_chart(fig_u, use_container_width=True)

    with tab_eval:
        st.subheader("Model Evaluation Metrics")
        p_at_k, r_at_k = evaluate_precision_recall_at_k(filtered_df, k=top_n, n_factors=n_factors)
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("SVD RMSE", f"{svd_eval.rmse:.4f}")
        e2.metric("SVD MAE", f"{svd_eval.mae:.4f}")
        e3.metric(f"Precision@{top_n}", f"{p_at_k:.2%}")
        e4.metric(f"Recall@{top_n}", f"{r_at_k:.2%}")

        st.divider()
        cold_path = Path("ColdStartProblem.md")
        if cold_path.exists():
            st.markdown(cold_path.read_text(encoding="utf-8"))

    with tab_notebooks:
        st.markdown(
            """
            This repository includes four educational Jupyter notebooks alongside the modular `src/` package and Streamlit dashboard:

            - **`ECommerce_Product_Recommendation_System.ipynb`** — End-to-end overview combining Rank-Based, User-Based CF, and SVD.
            - **`rank_based_product_recommendation.ipynb`** — Popularity & minimum-interaction filtering for Cold-Start users.
            - **`User_based_collaborative_filtering.ipynb`** — Cosine similarity user-neighborhood recommendation walkthrough.
            - **`Model_based_collaborative_filtering.ipynb`** — Sparse CSR matrix decomposition via SVD and RMSE evaluation.
            """
        )


if __name__ == "__main__":
    main()
