import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY is not set")


llm = ChatGroq(
    model="qwen/qwen3.6-27b",
    api_key=api_key,
    temperature=0.3
)


def generate_explanation(
    user_interests,
    recommended_interests,
    similarity,
    interest_overlap,
    age_difference,
    same_country
):
    prompt = f"""
You are a recommendation assistant.

Explain why the recommended user is a good match.

User interests:
{user_interests}

Recommended user interests:
{recommended_interests}

Semantic similarity: {similarity:.2f}
Common interests: {interest_overlap}
Age difference: {age_difference}
Same country: {same_country}

Give a short, natural explanation in 2-3 sentences.
Do not mention internal model names or technical implementation details.
"""

    response = llm.invoke(prompt)
    answer = response.content
    if "<think>" in answer and "</think>" in answer:
        answer = answer.split("</think>", 1)[1].strip()

    return answer


if __name__ == "__main__":
    result = generate_explanation(
        user_interests="Fashion Movies Books",
        recommended_interests="Fashion Movies Books",
        similarity=0.984134,
        interest_overlap=3,
        age_difference=4,
        same_country=0
    )

    print("LLM Explanation:")
    print(result)