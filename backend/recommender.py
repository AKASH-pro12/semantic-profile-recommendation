import os
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics.pairwise import cosine_similarity


# // Project root path //

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# // Saved ML artifacts //

DATA_DIR = os.path.join(BASE_DIR, "data")

CLEAN_USERS_PATH = os.path.join(
    DATA_DIR,
    "clean_users.csv"
)

EMBEDDINGS_PATH = os.path.join(
    DATA_DIR,
    "user_embeddings.npy"
)

MODEL_PATH = os.path.join(
    DATA_DIR,
    "random_forest_model.pkl"
)


# // Load saved data and model //

clean_df = pd.read_csv(CLEAN_USERS_PATH)

embeddings = np.load(
    EMBEDDINGS_PATH
)

rf_model = joblib.load(
    MODEL_PATH
)


def parse_interests(value):
    """Convert interest text into a set of interests."""

    if pd.isna(value):
        return set()

    return set(
        interest.strip()
        for interest in str(value).split()
    )


def recommend_users(
    user_id,
    top_n=5,
    return_target_interests=False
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

    # // Target user's embedding //

    target_embedding = embeddings[
        target_index
    ].reshape(1, -1)

    # // Calculate semantic similarity //

    similarity_scores = cosine_similarity(
        target_embedding,
        embeddings
    )[0]

    # // Remove target user //

    similarity_scores[
        target_index
    ] = -1

    # // Get top candidates //

    top_indices = similarity_scores.argsort()[
        -top_n:
    ][::-1]

    recommendation_features = []

    for idx in top_indices:

        candidate_user = clean_df.iloc[
            idx
        ]

        # // Parse interests //

        interests_a = parse_interests(
            target_user["Clean_Interests"]
        )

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

    # // Sort by match probability //

    recommendations = recommendations.sort_values(
        by=[
            "Match_Probability",
            "Semantic_Similarity"
        ],
        ascending=False
    )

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