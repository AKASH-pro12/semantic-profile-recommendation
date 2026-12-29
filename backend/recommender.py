import os
import re
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics.pairwise import cosine_similarity


# // Canonical interest taxonomy (matches training data exactly) //

CANONICAL_INTERESTS = (
    "Business and entrepreneurship",
    "Social causes and activism",
    "Finance and investments",
    "Education and learning",
    "Cars and automobiles",
    "Parenting and family",
    "Health and wellness",
    "Outdoor activities",
    "Food and dining",
    "DIY and crafts",
    "Photography",
    "Technology",
    "Gardening",
    "Politics",
    "Cooking",
    "Fashion",
    "Fitness",
    "History",
    "Science",
    "Beauty",
    "Gaming",
    "Movies",
    "Nature",
    "Sports",
    "Travel",
    "Books",
    "Music",
    "Pets",
    "Art",
)

_CANONICAL_INTEREST_PATTERN = re.compile(
    r"(?<!\S)(?:"
    + "|".join(re.escape(interest) for interest in CANONICAL_INTERESTS)
    + r")(?!\S)"
)


# // Project root path //

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# // Saved ML artifacts //

DATA_DIR = os.path.join(BASE_DIR, "data")
DEFAULT_ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
OPT_EMBEDDINGS_NAME = "user_embeddings_dedup_f16.npz"
ORIG_EMBEDDINGS_NAME = "user_embeddings.npy"


def _resolve_artifact_dir():
    """Choose artifact directory from ARTIFACTS_DIR, else ./artifacts (if present), else ./data."""

    env_dir = (os.getenv("ARTIFACTS_DIR") or "").strip()
    if env_dir:
        return env_dir if os.path.isabs(env_dir) else os.path.join(BASE_DIR, env_dir)

    if os.path.isfile(os.path.join(DEFAULT_ARTIFACTS_DIR, OPT_EMBEDDINGS_NAME)):
        return DEFAULT_ARTIFACTS_DIR

    return DATA_DIR


ARTIFACTS_DIR = _resolve_artifact_dir()

CLEAN_USERS_PATH = os.path.join(
    ARTIFACTS_DIR,
    "clean_users.csv"
)

OPT_EMBEDDINGS_PATH = os.path.join(
    ARTIFACTS_DIR,
    OPT_EMBEDDINGS_NAME
)

ORIG_EMBEDDINGS_PATH = os.path.join(
    ARTIFACTS_DIR,
    ORIG_EMBEDDINGS_NAME
)

# Kept for backwards compatibility
EMBEDDINGS_PATH = (
    OPT_EMBEDDINGS_PATH
    if os.path.isfile(OPT_EMBEDDINGS_PATH)
    else ORIG_EMBEDDINGS_PATH
)

MODEL_PATH = os.path.join(
    ARTIFACTS_DIR,
    "random_forest_model.pkl"
)


def _require_file(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Required runtime artifact not found: {path}. "
            "Run 'python scripts/download_artifacts.py' (with HF_HUB_REPO_ID set) "
            "or 'python scripts/optimize_artifacts.py', or configure ARTIFACTS_DIR."
        )


def _load_embeddings():
    """Load deduplicated float16 .npz when available, otherwise original float32 .npy."""

    if os.path.isfile(OPT_EMBEDDINGS_PATH):
        with np.load(OPT_EMBEDDINGS_PATH) as npz:
            unique_emb = npz["embeddings"].astype(np.float32)
            row_map = npz["row_to_unique"].astype(np.int32)
        norms = np.linalg.norm(unique_emb, axis=1, keepdims=True)
        unique_emb = unique_emb / np.maximum(norms, 1e-12)
        return unique_emb, row_map, "dedup_f16"

    _require_file(ORIG_EMBEDDINGS_PATH)
    return np.load(ORIG_EMBEDDINGS_PATH), None, "float32"


# // Load saved data and model //

_require_file(CLEAN_USERS_PATH)
_require_file(MODEL_PATH)

clean_df = pd.read_csv(CLEAN_USERS_PATH)

embeddings, row_to_unique, EMBEDDING_MODE = _load_embeddings()

rf_model = joblib.load(
    MODEL_PATH
)


def parse_interests(value):
    """Parse interest text into the canonical set of interests used in training."""

    if pd.isna(value):
        return set()

    text = str(value).strip()
    if not text:
        return set()

    # Raw training format: comma-separated quoted interests (e.g. "'Movies', 'DIY and crafts'")
    if "," in text:
        cleaned = text.replace("'", "")
        return {
            interest.strip()
            for interest in cleaned.split(",")
            if interest.strip()
        }

    # Served format (Clean_Interests): deduplicated canonical interests joined by spaces
    parsed = set()
    cursor = 0

    for match in _CANONICAL_INTEREST_PATTERN.finditer(text):
        residual = text[cursor:match.start()].strip()
        if residual:
            parsed.add(residual)
        parsed.add(match.group(0))
        cursor = match.end()

    trailing = text[cursor:].strip()
    if trailing:
        parsed.add(trailing)

    return parsed


def user_exists(user_id):
    """Return True if the given UserID exists in the loaded dataset."""

    return bool((clean_df["UserID"] == user_id).any())


def recommend_users(
    user_id,
    top_n=5,
    return_target_interests=False,
    country=None,
    min_age=None,
    max_age=None,
    candidate_pool=None,
):

    # // Find target user //

    matching_rows = clean_df.index[
        clean_df["UserID"] == user_id
    ]

    if len(matching_rows) == 0:
        return [] if not return_target_interests else {
            "target_interests": "",
            "recommendations": []
        }

    target_index = matching_rows[0]

    target_user = clean_df.iloc[
        target_index
    ]

    if top_n <= 0:
        return [] if not return_target_interests else {
            "target_interests": str(target_user["Clean_Interests"]),
            "recommendations": []
        }

    # // Calculate semantic similarity //

    if row_to_unique is not None:
        unique_idx = row_to_unique[target_index]
        unique_scores = embeddings @ embeddings[unique_idx]
        similarity_scores = unique_scores[row_to_unique].copy()
    else:
        target_embedding = embeddings[
            target_index
        ].reshape(1, -1)

        similarity_scores = cosine_similarity(
            target_embedding,
            embeddings
        )[0].copy()

    # // Remove target user //

    similarity_scores[
        target_index
    ] = -np.inf

    # // Optional pre-ranking filters //

    has_filters = any(
        val is not None and str(val).strip() != ""
        for val in (country, min_age, max_age)
    )

    if has_filters:
        eligible_mask = np.ones(len(clean_df), dtype=bool)
        eligible_mask[target_index] = False

        if country is not None and str(country).strip():
            eligible_mask &= (clean_df["Country"].to_numpy() == str(country).strip())
        if min_age is not None:
            eligible_mask &= (clean_df["Age"].to_numpy() >= int(min_age))
        if max_age is not None:
            eligible_mask &= (clean_df["Age"].to_numpy() <= int(max_age))

        eligible_count = int(np.sum(eligible_mask))
        if eligible_count == 0:
            return [] if not return_target_interests else {
                "target_interests": str(target_user["Clean_Interests"]),
                "recommendations": []
            }

        similarity_scores[~eligible_mask] = -np.inf
        pool_size = min(
            eligible_count,
            int(candidate_pool) if candidate_pool else max(top_n * 4, 25),
        )
    else:
        pool_size = min(
            len(clean_df) - 1,
            int(candidate_pool) if candidate_pool else int(top_n),
        )

    # // Get top candidates deterministically: similarity DESC, then UserID ASC //

    user_ids = clean_df["UserID"].to_numpy()
    ordered_indices = np.lexsort((user_ids, -similarity_scores))
    top_indices = [
        int(idx) for idx in ordered_indices[:pool_size]
        if np.isfinite(similarity_scores[idx])
    ]

    if not top_indices:
        return [] if not return_target_interests else {
            "target_interests": str(target_user["Clean_Interests"]),
            "recommendations": []
        }

    recommendation_features = []
    interests_a = parse_interests(
        target_user["Clean_Interests"]
    )

    for idx in top_indices:

        candidate_user = clean_df.iloc[
            idx
        ]

        # // Parse interests //

        interests_b = parse_interests(
            candidate_user["Clean_Interests"]
        )

        # // Create recommendation features //

        recommendation_features.append({

            "UserID": int(
                candidate_user["UserID"]
            ),

            "Semantic_Similarity": float(
                similarity_scores[idx]
            ),

            "Interest_Overlap": len(
                interests_a.intersection(
                    interests_b
                )
            ),

            "Age_Difference": abs(
                int(target_user["Age"])
                - int(candidate_user["Age"])
            ),

            "Same_Country": int(
                target_user["Country"]
                == candidate_user["Country"]
            )
        })

    recommendations = pd.DataFrame(
        recommendation_features
    )

    # // Features expected by Random Forest //

    rf_input = recommendations[
        [
            "Semantic_Similarity",
            "Interest_Overlap",
            "Age_Difference",
            "Same_Country"
        ]
    ]

    # // Predict match probability //

    recommendations[
        "Match_Probability"
    ] = rf_model.predict_proba(
        rf_input
    )[:, 1]

    # // Keep only matching users //

    recommendations = recommendations[
        recommendations[
            "Match_Probability"
        ] >= 0.5
    ]

    # // Sort by match probability, similarity, then UserID ascending //

    recommendations = recommendations.sort_values(
        by=[
            "Match_Probability",
            "Semantic_Similarity",
            "UserID"
        ],
        ascending=[False, False, True]
    ).head(top_n)

    # // Add user details //

    recommendations = recommendations.merge(
        clean_df[
            [
                "UserID",
                "Gender",
                "Age",
                "Clean_Interests",
                "City",
                "Country"
            ]
        ],
        on="UserID",
        how="left"
    )

    # // Convert DataFrame to records //

    recommendation_records = (
        recommendations.to_dict(
            orient="records"
        )
    )

    # // Return target interests when required //
    
    if return_target_interests:

        return {
            "target_interests": str(
                target_user["Clean_Interests"]
            ),

            "recommendations": (
                recommendation_records
            )
        }

    return recommendation_records