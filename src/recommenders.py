"""Rank-Based, User-Based Collaborative Filtering, SVD Model-Based, and Hybrid Recommenders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity

from .data_loader import get_catalog_dataframe


def attach_product_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Enrich recommendation DataFrames with human-readable product names and categories."""
    if df.empty:
        return df
    catalog = get_catalog_dataframe()
    merged = df.merge(catalog, on="prod_id", how="left")
    merged["product_name"] = merged["product_name"].fillna("Electronics Item " + merged["prod_id"].astype(str))
    merged["category"] = merged["category"].fillna("Electronics")
    return merged


class RankBasedRecommender:
    """Popularity & Bayesian-weighted rating recommender for Cold-Start users."""

    def __init__(self, ratings_df: pd.DataFrame) -> None:
        self.ratings_df = ratings_df
        self.product_stats = self._compute_stats()

    def _compute_stats(self) -> pd.DataFrame:
        if self.ratings_df.empty:
            return pd.DataFrame(columns=["prod_id", "avg_rating", "rating_count", "weighted_score"])

        stats = (
            self.ratings_df.groupby("prod_id")["rating"]
            .agg(avg_rating="mean", rating_count="count")
            .reset_index()
        )
        global_mean = float(self.ratings_df["rating"].mean())
        m = max(float(stats["rating_count"].quantile(0.25)), 1.0)
        # IMDB/Bayesian weighted rating prevents single-5-star outliers from dominating
        v = stats["rating_count"].astype(float)
        r = stats["avg_rating"].astype(float)
        stats["weighted_score"] = ((v / (v + m)) * r + (m / (v + m)) * global_mean).round(4)
        stats["avg_rating"] = stats["avg_rating"].round(3)
        return stats.sort_values(by=["weighted_score", "rating_count"], ascending=False).reset_index(drop=True)

    def recommend(self, top_n: int = 5, min_interactions: int = 5) -> pd.DataFrame:
        """Return top-N products meeting the minimum rating count threshold."""
        if self.product_stats.empty:
            return self.product_stats

        eligible = self.product_stats[self.product_stats["rating_count"] >= min_interactions].copy()
        if eligible.empty:
            eligible = self.product_stats.copy()

        top = eligible.head(top_n).copy()
        top["score"] = top["weighted_score"]
        top["strategy"] = "Rank-Based Popularity"
        return attach_product_metadata(top)


class UserBasedRecommender:
    """Cosine-similarity User-Based Collaborative Filtering recommender."""

    def __init__(self, ratings_df: pd.DataFrame) -> None:
        self.ratings_df = ratings_df
        self.interaction_matrix = self._build_matrix()
        self.user_ids = list(self.interaction_matrix.index)
        self.user_index = {uid: idx for idx, uid in enumerate(self.user_ids)}
        self.similarity_matrix = (
            cosine_similarity(self.interaction_matrix.values)
            if len(self.user_ids) > 0
            else np.empty((0, 0))
        )

    def _build_matrix(self) -> pd.DataFrame:
        if self.ratings_df.empty:
            return pd.DataFrame()
        return self.ratings_df.pivot_table(
            index="user_id",
            columns="prod_id",
            values="rating",
            fill_value=0.0,
        )

    def similar_users(self, user_id: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Return most similar peer users and their cosine similarity scores."""
        if user_id not in self.user_index:
            return []
        idx = self.user_index[user_id]
        sims = self.similarity_matrix[idx]
        order = np.argsort(sims)[::-1]
        peers: list[tuple[str, float]] = []
        for peer_idx in order:
            if peer_idx == idx:
                continue
            sim_val = float(sims[peer_idx])
            if sim_val <= 0.0:
                break
            peers.append((self.user_ids[peer_idx], round(sim_val, 4)))
            if len(peers) >= top_k:
                break
        return peers

    def recommend(self, user_id: str, top_n: int = 5, neighbor_k: int = 15) -> pd.DataFrame:
        """Predict scores for unseen products using similarity-weighted neighbor ratings."""
        if user_id not in self.user_index or self.interaction_matrix.empty:
            return pd.DataFrame(columns=["prod_id", "score", "peer_support", "strategy"])

        peers = self.similar_users(user_id, top_k=neighbor_k)
        if not peers:
            return pd.DataFrame(columns=["prod_id", "score", "peer_support", "strategy"])

        user_row = self.interaction_matrix.loc[user_id]
        seen_prods = set(user_row[user_row > 0].index)

        weighted_sums: dict[str, float] = {}
        sim_totals: dict[str, float] = {}
        support_counts: dict[str, int] = {}

        for peer_id, sim_score in peers:
            peer_ratings = self.interaction_matrix.loc[peer_id]
            rated_items = peer_ratings[peer_ratings > 0]
            for prod_id, rating_val in rated_items.items():
                if prod_id in seen_prods:
                    continue
                weighted_sums[prod_id] = weighted_sums.get(prod_id, 0.0) + sim_score * float(rating_val)
                sim_totals[prod_id] = sim_totals.get(prod_id, 0.0) + sim_score
                support_counts[prod_id] = support_counts.get(prod_id, 0) + 1

        if not weighted_sums:
            return pd.DataFrame(columns=["prod_id", "score", "peer_support", "strategy"])

        rows = []
        for prod_id, w_sum in weighted_sums.items():
            pred_rating = w_sum / max(sim_totals[prod_id], 1e-9)
            rows.append(
                {
                    "prod_id": prod_id,
                    "score": round(min(max(pred_rating, 1.0), 5.0), 4),
                    "peer_support": support_counts[prod_id],
                    "strategy": "User-Based Collaborative Filtering",
                }
            )

        recs = pd.DataFrame(rows).sort_values(
            by=["score", "peer_support"],
            ascending=False,
        ).head(top_n)
        return attach_product_metadata(recs)


@dataclass(frozen=True)
class SVDEvaluation:
    """Offline reconstruction error metrics for the SVD recommender."""

    rmse: float
    mae: float
    latent_factors: int


class SVDRecommender:
    """Model-Based Matrix Factorization recommender using sparse SVD."""

    def __init__(self, ratings_df: pd.DataFrame, n_factors: int = 20) -> None:
        self.ratings_df = ratings_df
        self.interaction_matrix = (
            ratings_df.pivot_table(
                index="user_id",
                columns="prod_id",
                values="rating",
                fill_value=0.0,
            )
            if not ratings_df.empty
            else pd.DataFrame()
        )
        self.n_factors = self._resolve_n_factors(n_factors)
        self.preds_df = self._fit_svd()

    def _resolve_n_factors(self, requested: int) -> int:
        if self.interaction_matrix.empty:
            return 0
        min_dim = min(self.interaction_matrix.shape)
        if min_dim <= 2:
            return 1
        return min(max(1, requested), min_dim - 1)

    def _fit_svd(self) -> pd.DataFrame:
        if self.interaction_matrix.empty or self.n_factors < 1:
            return pd.DataFrame()

        mat = self.interaction_matrix.values.astype(float)
        # Demean per user over observed ratings to avoid zero-bias distortion
        user_means = np.where(
            (mat > 0).sum(axis=1) > 0,
            mat.sum(axis=1) / np.maximum((mat > 0).sum(axis=1), 1),
            3.0,
        )
        centered = np.where(mat > 0, mat - user_means[:, None], 0.0)
        sparse_mat = csr_matrix(centered)

        u, sigma, vt = svds(sparse_mat, k=self.n_factors)
        reconstructed = np.dot(np.dot(u, np.diag(sigma)), vt) + user_means[:, None]
        reconstructed = np.clip(reconstructed, 1.0, 5.0)

        return pd.DataFrame(
            reconstructed,
            index=self.interaction_matrix.index,
            columns=self.interaction_matrix.columns,
        )

    def recommend(self, user_id: str, top_n: int = 5) -> pd.DataFrame:
        """Recommend unseen products with highest predicted SVD ratings."""
        if self.preds_df.empty or user_id not in self.preds_df.index:
            return pd.DataFrame(columns=["prod_id", "score", "strategy"])

        actual_row = self.interaction_matrix.loc[user_id]
        pred_row = self.preds_df.loc[user_id]
        unseen_mask = actual_row == 0

        candidates = pd.DataFrame(
            {
                "prod_id": pred_row.index[unseen_mask],
                "score": np.round(pred_row.values[unseen_mask], 4),
                "strategy": f"Model-Based SVD (k={self.n_factors})",
            }
        )
        top = candidates.sort_values(by="score", ascending=False).head(top_n)
        return attach_product_metadata(top)

    def evaluate(self) -> SVDEvaluation:
        """Compute RMSE and MAE across all observed user-item ratings."""
        if self.preds_df.empty:
            return SVDEvaluation(rmse=0.0, mae=0.0, latent_factors=0)

        actual = self.interaction_matrix.values
        preds = self.preds_df.values
        observed_mask = actual > 0
        if not np.any(observed_mask):
            return SVDEvaluation(rmse=0.0, mae=0.0, latent_factors=self.n_factors)

        y_true = actual[observed_mask]
        y_pred = preds[observed_mask]
        return SVDEvaluation(
            rmse=round(float(root_mean_squared_error(y_true, y_pred)), 4),
            mae=round(float(mean_absolute_error(y_true, y_pred)), 4),
            latent_factors=self.n_factors,
        )


class HybridRecommender:
    """Cold-start-aware router blending Rank-Based, User-Based CF, and SVD predictions."""

    def __init__(self, ratings_df: pd.DataFrame, n_factors: int = 20) -> None:
        self.ratings_df = ratings_df
        self.rank_model = RankBasedRecommender(ratings_df)
        self.user_cf_model = UserBasedRecommender(ratings_df)
        self.svd_model = SVDRecommender(ratings_df, n_factors=n_factors)

    def recommend(
        self,
        user_id: str,
        top_n: int = 5,
        min_cold_start_interactions: int = 3,
    ) -> Tuple[pd.DataFrame, str]:
        """Route cold-start users to Rank-Based or blend CF + SVD for active users."""
        user_interactions = int((self.ratings_df["user_id"] == user_id).sum())
        if user_interactions < min_cold_start_interactions:
            recs = self.rank_model.recommend(top_n=top_n, min_interactions=3)
            recs["strategy"] = "Hybrid Cold-Start Fallback (Rank-Based)"
            return recs, "cold_start"

        cf_recs = self.user_cf_model.recommend(user_id, top_n=top_n * 3)
        svd_recs = self.svd_model.recommend(user_id, top_n=top_n * 3)

        cf_map = dict(zip(cf_recs["prod_id"], cf_recs["score"])) if not cf_recs.empty else {}
        svd_map = dict(zip(svd_recs["prod_id"], svd_recs["score"])) if not svd_recs.empty else {}
        all_pids = set(cf_map.keys()) | set(svd_map.keys())

        if not all_pids:
            recs = self.rank_model.recommend(top_n=top_n, min_interactions=3)
            recs["strategy"] = "Hybrid Popular Fallback"
            return recs, "fallback"

        rows = []
        for pid in all_pids:
            cf_s = cf_map.get(pid)
            svd_s = svd_map.get(pid)
            if cf_s is not None and svd_s is not None:
                blended = 0.5 * cf_s + 0.5 * svd_s
            else:
                blended = cf_s if cf_s is not None else float(svd_s)
            rows.append(
                {
                    "prod_id": pid,
                    "score": round(blended, 4),
                    "strategy": "Hybrid (User-CF + SVD)",
                }
            )

        out = pd.DataFrame(rows).sort_values(by="score", ascending=False).head(top_n)
        return attach_product_metadata(out), "personalized"


def evaluate_precision_recall_at_k(
    ratings_df: pd.DataFrame,
    k: int = 5,
    rating_threshold: float = 4.0,
    n_factors: int = 15,
    max_eval_users: int = 30,
) -> tuple[float, float]:
    """Hold out one liked item per eligible user and compute Precision@K and Recall@K."""
    if ratings_df.empty:
        return 0.0, 0.0

    liked = ratings_df[ratings_df["rating"] >= rating_threshold]
    user_counts = liked["user_id"].value_counts()
    eligible_users = user_counts[user_counts >= 2].index.tolist()[:max_eval_users]
    if not eligible_users:
        return 0.0, 0.0

    held_out_rows = []
    train_df = ratings_df.copy()
    for uid in eligible_users:
        user_liked = train_df[(train_df["user_id"] == uid) & (train_df["rating"] >= rating_threshold)]
        hold_idx = user_liked.index[-1]
        held_out_rows.append((uid, str(train_df.loc[hold_idx, "prod_id"])))
        train_df = train_df.drop(index=hold_idx)

    hybrid = HybridRecommender(train_df, n_factors=n_factors)
    hits = 0
    for uid, target_pid in held_out_rows:
        recs, _ = hybrid.recommend(uid, top_n=k)
        if target_pid in set(recs["prod_id"].tolist()):
            hits += 1

    n_eval = len(held_out_rows)
    precision_at_k = hits / (n_eval * k)
    recall_at_k = hits / n_eval
    return round(precision_at_k, 4), round(recall_at_k, 4)
