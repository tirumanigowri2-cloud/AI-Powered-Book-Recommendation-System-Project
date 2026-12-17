import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from wordcloud import WordCloud, STOPWORDS
import matplotlib.pyplot as plt
import io

# --- Page Configuration ---
st.set_page_config(
    page_title="Semantic Topic Modeling & Recommendation",
    page_icon="📚",
    layout="wide",
)

# --- Custom Styles (Modern Look) ---
st.markdown("""
    <style>
    .reportview-container {
        background: #f0f2f6;
    }
    .main .block-container {
        padding-top: 2rem;
        padding-right: 2rem;
        padding-left: 2rem;
        padding-bottom: 2rem;
    }
    .st-d0 {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    h1 {
        color: #2b3a55;
        text-align: center;
        font-size: 3rem;
        font-weight: 600;
        margin-bottom: 1rem;
    }
    h2, h3 {
        color: #555;
        font-weight: 500;
    }
    .stSelectbox, .stTextInput {
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        border: none;
    }
    .stButton>button {
        background-color: #f7a072;
        color: white;
        border-radius: 8px;
        font-weight: bold;
        border: none;
        padding: 10px 20px;
    }
    .stButton>button:hover {
        background-color: #e58a60;
    }
    </style>
    """, unsafe_allow_html=True)

# --- Data Loading and Caching ---
@st.cache_data
def load_data():
    df = pd.read_csv("book.csv")
    df.drop(columns=["Unnamed: 0"], inplace=True)
    df.dropna(subset=['description'], inplace=True)
    df.reset_index(drop=True, inplace=True)
    df['title'] = df['title'].fillna('')
    df['title_length'] = df['title'].str.len()
    return df

@st.cache_data
def load_and_fit_vectorizer(df):
    tfidf = TfidfVectorizer(
        max_df=0.8,
        min_df=5,
        stop_words='english',
        ngram_range=(1, 2)
    )
    tfidf_matrix = tfidf.fit_transform(df['description'])
    return tfidf, tfidf_matrix

def get_similar_books(book_id, df, tfidf_matrix, top_n=5):
    """
    Function to get similar books based on cosine similarity of descriptions.
    """
    index_lookup = pd.Series(df.index, index=df['book_id']).drop_duplicates()
    if book_id not in index_lookup:
        st.error(f"Book with ID {book_id} not found in the dataset.")
        return pd.DataFrame()
    
    idx = index_lookup[book_id]
    cos_sim = cosine_similarity(tfidf_matrix[idx:idx+1], tfidf_matrix)
    sim_scores = list(enumerate(cos_sim[0]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    top_idxs = [i for i, _ in sim_scores[1:top_n+1]]
    return df.iloc[top_idxs][['title', 'authors']]

# Load data and model
df = load_data()
tfidf, tfidf_matrix = load_and_fit_vectorizer(df)
index_lookup = pd.Series(df.index, index=df['book_id']).drop_duplicates()

# --- App Title and Introduction ---
st.title("📚 Book Recommendation System")
st.markdown("""
    This app recommends books based on content-based filtering.
    It uses TF-IDF vectorization and cosine similarity on book descriptions
    to find the most similar books in the dataset.
""")
st.markdown("---")

# --- Top 5 Random Books Section ---
st.subheader("Top Picks For You!")
random_books = df.sample(n=5)[['title', 'authors', 'average_rating', 'image_url']]

cols = st.columns(5)
for i, book in enumerate(random_books.itertuples()):
    with cols[i]:
        st.image(book.image_url, use_container_width=True)
        st.markdown(f"**{book.title}**")
        st.markdown(f"*{book.authors}*")
        st.markdown(f"**Rating:** {book.average_rating:.2f} ⭐")
        
st.markdown("---")

# --- Recommendation Section ---
st.subheader("Find Similar Books")

book_titles = df['title'].tolist()
selected_title = st.selectbox("Select a book to get recommendations:", book_titles)

if st.button("Get Recommendations"):
    if selected_title:
        selected_book = df[df['title'] == selected_title].iloc[0]
        selected_book_id = selected_book['book_id']

        st.markdown(f"### Books similar to '{selected_book.title}'")

        recommendations = get_similar_books(selected_book_id, df, tfidf_matrix)
        
        if not recommendations.empty:
            for _, row in recommendations.iterrows():
                st.markdown(f"- **{row['title']}** by {row['authors']}")
        else:
            st.warning("No similar books found.")
    else:
        st.warning("Please select a book.")

st.markdown("---")

# --- Authors Section ---
st.subheader("Explore Books by Author")
author_list = df['authors'].unique().tolist()
selected_author = st.selectbox("Select an author to view their books:", sorted(author_list))

if selected_author:
    author_books = df[df['authors'] == selected_author].sort_values(by='average_rating', ascending=False)
    st.markdown(f"### Books by {selected_author}")

    if not author_books.empty:
        # Create columns for a card-like layout
        num_books = len(author_books)
        num_cols = 5  # Display 3 books per row
        rows = num_books // num_cols if num_books % num_cols == 0 else (num_books // num_cols) + 1
        
        for i in range(rows):
            cols = st.columns(num_cols)
            for j in range(num_cols):
                index = i * num_cols + j
                if index < num_books:
                    book = author_books.iloc[index]
                    with cols[j]:
                        st.image(book.image_url, use_container_width=True, caption=book.title)
                        st.markdown(f"**Title:** {book.title}")
                        st.markdown(f"**Avg Rating:** {book.average_rating:.2f} ⭐")
                        st.markdown(f"**Publication Year:** {int(book.original_publication_year)}")
    else:
        st.warning("No books found for this author.")