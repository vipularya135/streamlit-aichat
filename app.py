import streamlit as st
import pandas as pd
import requests
import os
import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Constants
FILE_PATH = "4_updated_professor_data.csv"
DEFAULT_TOP_K = 5


def _choose_text_fields(df: pd.DataFrame):
    """Return a sensible list of text columns present in the dataframe."""
    candidate_fields = [
        "Research Interest 1",
        "Research Interest 2",
        "Research Interests",
        "Research Domain",
        "Department",
        "Institution",
        "Affiliation",
        "College/Company",
        "College",
        "Research Interest",
        # also include common shorter names
        "Research",
        "Interests",
    ]
    fields = [f for f in candidate_fields if f in df.columns]
    if not fields:
        # fallback: use all string/object columns except the name column
        fields = [c for c in df.select_dtypes(include=["object"]).columns.tolist()]
        # prefer to keep Name as first column but we don't want it in combined text
        if "Name" in fields:
            fields = [c for c in fields if c != "Name"]
    return fields


def get_local_recommendations(user_query: str, top_k: int = DEFAULT_TOP_K) -> pd.DataFrame:
    """Return top_k professor rows from the CSV ranked by TF-IDF cosine similarity to the query.

    Guarantees:
    - No repeated professors (deduplicated by Name, case-insensitive).
    - Returns a Pandas DataFrame with all original columns plus a 'Similarity' column.
    """
    df = pd.read_csv(FILE_PATH)

    # Ensure there's a Name column
    if "Name" not in df.columns:
        # try common alternatives
        possible_name_cols = [c for c in df.columns if "name" in c.lower()]
        if possible_name_cols:
            df = df.rename(columns={possible_name_cols[0]: "Name"})
        else:
            # create synthetic name column from first two object cols
            obj_cols = df.select_dtypes(include=["object"]).columns.tolist()
            if obj_cols:
                df["Name"] = df[obj_cols[0]].astype(str)
            else:
                df["Name"] = df.index.astype(str)

    text_fields = _choose_text_fields(df)
    if not text_fields:
        df["combined_text"] = df["Name"].fillna("")
    else:
        df["combined_text"] = df[text_fields].fillna("").agg(" ".join, axis=1)

    # If all combined_text is empty, fall back to Name
    if df["combined_text"].str.strip().replace("", pd.NA).isna().all():
        df["combined_text"] = df["Name"].fillna("")

    # TF-IDF similarity
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        tfidf_matrix = vectorizer.fit_transform(df["combined_text"].values)
    except Exception:
        # If vectorizer fails (e.g., empty corpus), return empty DataFrame
        return pd.DataFrame(columns=list(df.columns) + ["Similarity"])

    query_vec = vectorizer.transform([user_query])
    similarity_scores = cosine_similarity(query_vec, tfidf_matrix).flatten()

    df = df.copy()
    df["Similarity"] = similarity_scores

    # Deduplicate by Name (case-insensitive), keeping the highest similarity entry
    df["_name_key"] = df["Name"].fillna("").astype(str).str.strip().str.casefold()
    df_sorted = df.sort_values(["_name_key", "Similarity"], ascending=[True, False])
    df_deduped = df_sorted.drop_duplicates(subset=["_name_key"], keep="first").drop(columns=["_name_key"])

    # Get top_k by similarity
    top_df = df_deduped.sort_values("Similarity", ascending=False).head(top_k)

    # Return only the original CSV columns (do not expose internal `combined_text`, `Similarity`)
    # Hide 'Affiliation' and 'College/Company' as requested
    unwanted = {"combined_text", "Similarity", "Affiliation", "College/Company"}
    final_cols = [c for c in top_df.columns if c not in unwanted]
    return top_df[final_cols]


# Streamlit UI
st.title("Professor Recommendation System")

user_query = st.text_input("Enter your research query:", "I want to collaborate on Generative AI and LLM Domains.")
num_results = st.number_input("Number of results", min_value=1, max_value=50, value=5, step=1)

if st.button("Find Professors"):
    if not user_query or not user_query.strip():
        st.warning("Please enter a valid query.")
    else:
        with st.spinner("Computing recommendations..."):
            try:
                results = get_local_recommendations(user_query, top_k=int(num_results))
            except Exception as e:
                st.error(f"Failed to compute recommendations: {e}")
                results = pd.DataFrame()

        if results.empty:
            st.info("No recommendations found.")
        else:
            st.write(f"Top {len(results)} matching professors:")
            # Display all columns for the selected professors
            st.dataframe(results.reset_index(drop=True))
            # Also provide a plain text view if user prefers
            # Detailed table displayed above. Plain-text output and internal fields are hidden.
    all_responses = []
