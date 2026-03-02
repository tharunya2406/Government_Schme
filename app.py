import streamlit as st
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# -----------------------------
# LOAD DATASET
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("schemes.csv")
    df.fillna("", inplace=True)

    # Combine relevant text for embedding
    df["combined_text"] = (
        df["scheme_name"] + " " +
        df["details"] + " " +
        df["benefits"] + " " +
        df["eligibility"] + " " +
        df["schemeCategory"] + " " +
        df["tags"]
    )

    return df

df = load_data()

# -----------------------------
# CREATE EMBEDDINGS
# -----------------------------
@st.cache_resource
def create_index(data):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(data["combined_text"].tolist())
    
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))
    
    return model, index

model, index = create_index(df)

# -----------------------------
# SEARCH FUNCTION
# -----------------------------
def search_schemes(query, k=3):
    query_embedding = model.encode([query])
    distances, indices = index.search(np.array(query_embedding), k)
    return df.iloc[indices[0]]

# -----------------------------
# SIMPLE ELIGIBILITY CHECK
# -----------------------------
def check_eligibility(user_income, scheme):
    eligibility_text = scheme["eligibility"].lower()

    # Example: only checking income for now
    if "2 lakh" in eligibility_text:
        if user_income > 200000:
            return False

    return True

# -----------------------------
# STREAMLIT UI
# -----------------------------
st.title("Government Scheme AI Chatbot")

st.sidebar.header("Enter Your Details")

# New user details
name = st.sidebar.text_input("Full Name")
age = st.sidebar.number_input("Age", min_value=0)
income = st.sidebar.number_input("Annual Income", min_value=0)
education = st.sidebar.selectbox("Education", ["Select", "High School", "Undergraduate", "Postgraduate", "Doctorate"])
location = st.sidebar.text_input("Location")
profession = st.sidebar.text_input("Profession")
category_filter = st.sidebar.multiselect("Scheme Category (optional)", options=df["schemeCategory"].unique())

user_query = st.text_input("Ask about government schemes:")

if user_query:
    results = search_schemes(user_query)

    # Optional: filter by category if user selected
    if category_filter:
        results = results[results["schemeCategory"].isin(category_filter)]

    st.subheader(f"Matching Schemes for {name if name else 'You'}:")

    for _, row in results.iterrows():
        eligible = check_eligibility(income, row)

        st.markdown(f"### {row['scheme_name']}")
        st.write("**Category:**", row["schemeCategory"])
        st.write("**Benefits:**", row["benefits"])
        st.write("**Eligibility:**", row["eligibility"])
        st.write("**Documents Required:**", row["documents"])
        st.write("**How to Apply:**", row["application"])
        st.write("**Education Required:**", row.get("education", "Not specified"))
        st.write("**Location Specific:**", row.get("location", "All India"))
        st.write("**Target Profession:**", row.get("profession", "All"))

        if eligible:
            st.success("You may be eligible for this scheme.")
        else:
            st.error("You may NOT be eligible based on income.")

        st.markdown("---")