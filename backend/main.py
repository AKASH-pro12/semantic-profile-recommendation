import logging
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from backend.recommender import recommend_users, user_exists
from backend.explainer import FALLBACK_UNAVAILABLE, generate_explanation


logger = logging.getLogger(__name__)
EXPLANATION_DISABLED = "AI explanations are turned off for this search."


class HealthResponse(BaseModel):
    message: str


class RecommendationItem(BaseModel):
    UserID: int
    Gender: str
    Age: int
    Clean_Interests: str
    City: str
    Country: str
    Semantic_Similarity: float
    Interest_Overlap: int
    Age_Difference: int
    Same_Country: int
    Match_Probability: float
    Explanation: str


class RecommendationResponse(BaseModel):
    user_id: int
    recommendations: List[RecommendationItem]


app = FastAPI(
    title="Semantic Profile Recommendation API"
)


@app.get("/", response_model=HealthResponse)
def home():

    return HealthResponse(
        message="Semantic Profile Recommendation API is running"
    )


@app.get(
    "/recommend/{user_id}",
    response_model=RecommendationResponse,
    responses={
        404: {"description": "User ID not found"},
        422: {"description": "Invalid filter parameters"},
        500: {"description": "Internal server error"},
    },
)
def get_recommendations(
    user_id: int,
    top_n: int = Query(5, ge=1, le=20, description="Maximum number of recommendations to return"),
    country: Optional[str] = Query(None, description="Optional exact country filter"),
    min_age: Optional[int] = Query(None, ge=0, le=120, description="Optional minimum age filter"),
    max_age: Optional[int] = Query(None, ge=0, le=120, description="Optional maximum age filter"),
    include_explanations: bool = Query(True, description="Whether to generate Groq LLM explanations"),
):

    if min_age is not None and max_age is not None and min_age > max_age:
        raise HTTPException(
            status_code=422,
            detail="min_age cannot be greater than max_age."
        )

    if not user_exists(user_id):
        raise HTTPException(
            status_code=404,
            detail=f"User ID {user_id} was not found."
        )

    # // Get recommendations + target user interests //

    try:
        result = recommend_users(
            user_id,
            top_n=top_n,
            return_target_interests=True,
            country=country,
            min_age=min_age,
            max_age=max_age,
        )
    except Exception as exc:
        logger.error(
            "Recommendation generation failed for user %s (%s).",
            user_id,
            type(exc).__name__
        )
        raise HTTPException(
            status_code=500,
            detail="Failed to generate recommendations."
        ) from exc

    # // Extract target user's interests //

    user_interests = result[
        "target_interests"
    ]

    # // Extract recommended users //

    recommendations = result[
        "recommendations"
    ]

    # // Generate LLM explanation per recommendation //

    for recommendation in recommendations:

        if not include_explanations:
            recommendation["Explanation"] = EXPLANATION_DISABLED
            continue

        try:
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
        except Exception as exc:
            logger.warning(
                "Explanation failed for target=%s candidate=%s (%s).",
                user_id,
                recommendation.get("UserID"),
                type(exc).__name__
            )
            explanation = FALLBACK_UNAVAILABLE

        # // Add explanation to response //

        recommendation[
            "Explanation"
        ] = explanation

    return RecommendationResponse(
        user_id=user_id,
        recommendations=recommendations
    )