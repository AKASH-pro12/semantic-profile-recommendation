import streamlit as st
import requests
import pandas as pd


# // Page Configuration // 

st.set_page_config(
    page_title="Semantic Profile Recommendation",
    layout="wide"
)


# // Configuration //

API_URL = "http://127.0.0.1:8000"


# // Load Users //

@st.cache_data
def load_users():

    df = pd.read_csv("data/clean_users.csv")

    return df


users_df = load_users()


# // Header //

st.title("Semantic Profile Recommendation System")

st.write(
    "Profile recommendation using "
    "Semantic Similarity, Random Forest and LLM."
)


# // User Selection //

st.subheader("Select User")


user_ids = users_df["UserID"].tolist()

selected_user = st.selectbox(
    "Choose a User ID",
    user_ids
)


# // User Profile

user = users_df[
    users_df["UserID"] == selected_user
].iloc[0]


st.subheader("User Profile")

col1, col2, col3 = st.columns(3)


with col1:

    st.write("### User ID")
    st.write(int(user["UserID"]))

    st.write("### Gender")
    st.write(user["Gender"])


with col2:

    st.write("### Age")
    st.write(int(user["Age"]))

    st.write("### City")
    st.write(user["City"])


with col3:

    st.write("### Country")
    st.write(user["Country"])

    st.write("### Interests")
    st.write(user["Clean_Interests"])


# // Generate Recommendations //

st.divider()

if st.button(
    "Generate AI Recommendations",
    use_container_width=True
):

    with st.spinner("Finding the best profile matches..."):

        try:

            response = requests.get(
                f"{API_URL}/recommend/{selected_user}"
            )

            if response.status_code == 200:

                data = response.json()

                recommendations = data[
                    "recommendations"
                ]

                if len(recommendations) == 0:

                    st.warning(
                        "No suitable recommendations found."
                    )

                else:

                    st.success(
                        f"{len(recommendations)} recommendations found!"
                    )

                    st.subheader(
                        "Recommended Profiles"
                    )

                    # // Display Recommendations //

                    for i, recommendation in enumerate(
                        recommendations,
                        start=1
                    ):

                        st.markdown(
                            f"## {i}. User "
                            f"{recommendation['UserID']}"
                        )

                        col1, col2, col3 = st.columns(3)


                        with col1:

                            st.write(
                                "**Gender:**",
                                recommendation["Gender"]
                            )

                            st.write(
                                "**Age:**",
                                recommendation["Age"]
                            )

                            st.write(
                                "**City:**",
                                recommendation["City"]
                            )


                        with col2:

                            st.write(
                                "**Country:**",
                                recommendation["Country"]
                            )

                            st.write(
                                "**Interests:**",
                                recommendation[
                                    "Clean_Interests"
                                ]
                            )


                        with col3:

                            match_probability = (
                                recommendation[
                                    "Match_Probability"
                                ] * 100
                            )

                            similarity = (
                                recommendation[
                                    "Semantic_Similarity"
                                ] * 100
                            )

                            st.metric(
                                "Match Probability",
                                f"{match_probability:.1f}%"
                            )

                            st.metric(
                                "Semantic Similarity",
                                f"{similarity:.1f}%"
                            )


                        # // Recommendation Features //

                        st.write(
                            "**Interest Overlap:**",
                            recommendation[
                                "Interest_Overlap"
                            ]
                        )

                        st.write(
                            "**Age Difference:**",
                            recommendation[
                                "Age_Difference"
                            ],
                            "years"
                        )

                        st.write(
                            "**Same Country:**",
                            "Yes"
                            if recommendation[
                                "Same_Country"
                            ] == 1
                            else "No"
                        )

                        # // AI Explanation //

                        st.info(
                            "**AI Explanation:**\n\n"
                            + recommendation.get(
                                "Explanation",
                                "No explanation available."
                            )
                        )

                        st.divider()


            else:

                st.error(
                    f"API Error: {response.status_code}"
                )


        except requests.exceptions.ConnectionError:

            st.error(
                "Could not connect to FastAPI.\n\n"
                "Make sure the FastAPI server is running."
            )


        except Exception as e:

            st.error(
                f"Something went wrong: {e}"
            )