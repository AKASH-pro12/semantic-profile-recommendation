from fastapi import FastAPI
from backend.recommender import recommend_users
from backend.explainer import generate_explanation


app = FastAPI(
    title="Semantic Profile Recommendation API"
)


@app.get("/")
def home():

    return {
        "message": (
            "Semantic Profile Recommendation API "
            "is running"
        )
    }


@app.get("/recommend/{user_id}")
def get_recommendations(
    user_id: int
):

    # // Get recommendations + target user interests //

    result = recommend_users(
        user_id,
        top_n=5,
        return_target_interests=True
    )

    # // Extract target user's interests //

    user_interests = result[
        "target_interests"
    ]

    # // Extract recommended users //

    recommendations = result[
        "recommendations"
    ]

    # // Generate LLM explanation //

    for recommendation in recommendations:

        explanation = generate_explanation(

            user_interests=user_interests,

            recommended_interests=(
                recommendation[
                    "Clean_Interests"
                ]
            ),

            similarity=(
                recommendation[
                    "Semantic_Similarity"
                ]
            ),

            interest_overlap=(
                recommendation[
                    "Interest_Overlap"
                ]
            ),

            age_difference=(
                recommendation[
                    "Age_Difference"
                ]
            ),

            same_country=(
                recommendation[
                    "Same_Country"
                ]
            )
        )

        # // Add explanation to response //
        
        recommendation[
            "Explanation"
        ] = explanation

    return {
        "user_id": user_id,
        "recommendations": recommendations
    }