"""Automated pytest suite for ElectroRec AI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import (
    filter_active_interactions,
    generate_electronics_dataset,
    load_ratings_csv,
    summarize_dataset,
)
from src.recommenders import (
    HybridRecommender,
    RankBasedRecommender,
    SVDRecommender,
    UserBasedRecommender,
    evaluate_precision_recall_at_k,
)


def test_dataset_generation_filtering_and_summary(tmp_path: Path) -> None:
    df = generate_electronics_dataset(num_users=40, seed=7)
    assert len(df) > 150
    assert {"user_id", "prod_id", "rating", "timestamp"}.issubset(df.columns)

    csv_path = tmp_path / "ratings.csv"
    df.to_csv(csv_path, index=False, header=False)
    loaded = load_ratings_csv(csv_path)
    assert len(loaded) == len(df)

    filtered = filter_active_interactions(loaded, min_user_ratings=3, min_product_ratings=2)
    assert not filtered.empty
    summary = summarize_dataset(filtered)
    assert summary.num_ratings == len(filtered)
    assert 0.0 < summary.sparsity_pct < 100.0


def test_rank_based_recommender() -> None:
    df = generate_electronics_dataset(num_users=50, seed=42)
    rank = RankBasedRecommender(df)
    recs = rank.recommend(top_n=5, min_interactions=5)
    assert len(recs) == 5
    assert "weighted_score" in recs.columns
    assert "product_name" in recs.columns
    assert recs["weighted_score"].is_monotonic_decreasing


def test_user_based_cf_and_svd_and_hybrid() -> None:
    df = generate_electronics_dataset(num_users=60, seed=42)
    target_user = df["user_id"].iloc[0]

    cf = UserBasedRecommender(df)
    cf_recs = cf.recommend(target_user, top_n=5)
    assert not cf_recs.empty
    assert len(cf_recs) <= 5
    assert set(cf_recs["prod_id"]).isdisjoint(set(df[df["user_id"] == target_user]["prod_id"]))

    svd = SVDRecommender(df, n_factors=12)
    svd_recs = svd.recommend(target_user, top_n=5)
    assert len(svd_recs) == 5
    eval_res = svd.evaluate()
    assert 0.0 <= eval_res.rmse <= 4.0
    assert 0.0 <= eval_res.mae <= 4.0

    hybrid = HybridRecommender(df, n_factors=12)
    pers_recs, mode_p = hybrid.recommend(target_user, top_n=5)
    assert mode_p == "personalized"
    assert len(pers_recs) == 5

    cold_recs, mode_c = hybrid.recommend("UNSEEN_NEW_USER", top_n=5)
    assert mode_c == "cold_start"
    assert len(cold_recs) == 5


def test_precision_and_recall_at_k() -> None:
    df = generate_electronics_dataset(num_users=50, seed=99)
    p_at_5, r_at_5 = evaluate_precision_recall_at_k(df, k=5, n_factors=10, max_eval_users=15)
    assert 0.0 <= p_at_5 <= 1.0
    assert 0.0 <= r_at_5 <= 1.0


def test_streamlit_app_smoke() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.dataframe) >= 3
