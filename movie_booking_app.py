# movie_booking_app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import sqlite3
from datetime import datetime, timedelta
import requests
import json
import pickle
from scipy import sparse
import os

# ==================== CONFIGURATION ====================
st.set_page_config(page_title="CineMatch - Movie Booking", layout="wide", page_icon="🎬")

from dotenv import load_dotenv
load_dotenv()
# Use environment variable name TMDB_API_KEY (do NOT hardcode API keys)
TMDB_API_KEY = os.getenv("TMDB_API_KEY")  
TMDB_BASE_URL = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"

# ==================== DATABASE SETUP ====================
def init_db():
    """Initialize SQLite database for bookings"""
    conn = sqlite3.connect('bookings.db', check_same_thread=False)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS bookings
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  user_name TEXT,
                  user_email TEXT,
                  movie_title TEXT,
                  theater TEXT,
                  showtime TEXT,
                  seats TEXT,
                  booking_date TEXT,
                  total_price REAL)''')
    conn.commit()
    return conn

# ==================== DATA LOADING ====================
@st.cache_data
def load_movie_data():
    """Load cleaned CSV produced by data_prep.py and normalize columns safely."""
    df = pd.read_csv("movies_tmdb_clean.csv")

    # Normalize column names if needed
    if 'id' in df.columns and 'tmdb_id' not in df.columns:
        df = df.rename(columns={'id': 'tmdb_id'})

    # genres: movies_tmdb_clean.csv should have a readable genres string like "Action, Adventure"
    if 'genres' in df.columns:
        df['genres'] = df['genres'].fillna("").apply(lambda g: _genres_to_str(g))
    else:
        df['genres'] = ""

    # Ensure overview and title exist
    df['overview'] = df.get('overview', "").fillna("").astype(str)
    df['title'] = df.get('title', "").fillna("").astype(str)

    # rating column: rename if necessary
    if 'vote_average' in df.columns and 'rating' not in df.columns:
        df = df.rename(columns={'vote_average': 'rating'})
    if 'rating' not in df.columns:
        df['rating'] = np.nan

    # tmdb_id numeric
    if 'tmdb_id' in df.columns:
        try:
            df['tmdb_id'] = df['tmdb_id'].astype(int)
        except Exception:
            df['tmdb_id'] = pd.to_numeric(df['tmdb_id'], errors='coerce').fillna(0).astype(int)
    else:
        df['tmdb_id'] = range(1, len(df) + 1)

    # year column may or may not exist; try to extract from 'release_date' if missing
    if 'year' not in df.columns:
        if 'release_date' in df.columns:
            def _extract_year(x):
                try:
                    return int(str(x).split("-")[0])
                except Exception:
                    return np.nan
            df['year'] = df['release_date'].apply(_extract_year)
        else:
            df['year'] = np.nan

    return df

def _genres_to_str(g):
    """Convert genre-like fields to readable comma-separated string."""
    # If empty or nan
    if pd.isna(g) or g == "":
        return ""
    # If already a comma-separated string
    if isinstance(g, str):
        s = g.strip()
        # handle list-like strings: "['Action', 'Drama']" or "[{'id': 28, 'name': 'Action'}, ...]"
        if s.startswith('[') and s.endswith(']'):
            try:
                import ast
                parsed = ast.literal_eval(s)
                if isinstance(parsed, (list, tuple)):
                    # If elements are dicts with 'name'
                    names = []
                    for el in parsed:
                        if isinstance(el, dict) and 'name' in el:
                            names.append(str(el['name']))
                        else:
                            names.append(str(el))
                    return ", ".join([x for x in names if x])
            except Exception:
                # fallback: strip brackets and quotes
                s2 = s.strip("[]")
                s2 = s2.replace("'", "").replace('"', "")
                return ", ".join([part.strip() for part in s2.split(",") if part.strip()])
        # normal comma or pipe separated
        if "|" in s:
            return ", ".join([part.strip() for part in s.split("|") if part.strip()])
        return s
    # If it's a list
    elif isinstance(g, (list, tuple)):
        return ", ".join([str(x) for x in g])
    else:
        return str(g)

# ==================== POSTER FETCH ====================
def fetch_movie_poster(tmdb_id):
    """Fetch poster; returns full URL or placeholder and prints debug info to terminal."""
    placeholder = "https://via.placeholder.com/500x750?text=Movie+Poster"
    try:
        if not TMDB_API_KEY:
            print("fetch_movie_poster: TMDB_API_KEY not set")
            return placeholder
        if tmdb_id is None:
            print("fetch_movie_poster: tmdb_id is None")
            return placeholder
        tmdb_id = int(tmdb_id)
        url = f"{TMDB_BASE_URL}/movie/{tmdb_id}?api_key={TMDB_API_KEY}"
        r = requests.get(url, timeout=6)
        if r.status_code != 200:
            print(f"fetch_movie_poster: TMDB returned status {r.status_code} for id {tmdb_id}")
            return placeholder
        data = r.json()
        poster_path = data.get("poster_path")
        if poster_path:
            full = f"{TMDB_IMAGE_BASE}{poster_path}"
            try:
                head = requests.head(full, timeout=4)
                if head.status_code == 200:
                    return full
                else:
                    print(f"fetch_movie_poster: HEAD returned {head.status_code} for {full}")
                    return placeholder
            except Exception as e:
                print("fetch_movie_poster: HEAD check failed", e)
                return full
        else:
            print(f"fetch_movie_poster: no poster_path for id {tmdb_id}")
            return placeholder
    except Exception as e:
        print("fetch_movie_poster: exception", e)
        return placeholder


# ==================== RECOMMENDER ARTIFACTS LOADER ====================
@st.cache_resource
def load_recommender_artifacts():
    """
    Load precomputed artifacts: tfidf_vectorizer.pkl, tfidf_matrix.npz, nn_model.pkl
    Returns vectorizer, tfidf_matrix (sparse), nn_model
    """
    base = "."
    vec_path = os.path.join(base, "tfidf_vectorizer.pkl")
    mat_path = os.path.join(base, "tfidf_matrix.npz")
    nn_path = os.path.join(base, "nn_model.pkl")

    if not (os.path.exists(vec_path) and os.path.exists(mat_path) and os.path.exists(nn_path)):
        raise FileNotFoundError("Recommender artifacts not found. Run data_prep.py and build_recommender.py first to create tfidf_vectorizer.pkl, tfidf_matrix.npz and nn_model.pkl")

    with open(vec_path, "rb") as f:
        vectorizer = pickle.load(f)

    tfidf_matrix = sparse.load_npz(mat_path)

    with open(nn_path, "rb") as f:
        nn_model = pickle.load(f)

    return vectorizer, tfidf_matrix, nn_model

# ==================== RECOMMENDATION (uses NN model) ====================
def get_recommendations(movie_title, df, tfidf_matrix, nn_model, top_n=5):
    """Get movie recommendations using precomputed tfidf_matrix and nn_model."""
    # find index (case-insensitive)
    idxs = df[df['title'].str.lower() == movie_title.lower()].index
    if len(idxs) == 0:
        return pd.DataFrame()
    idx = idxs[0]

    # kneighbors expects 2D array-like vector; use sparse row
    try:
        distances, indices = nn_model.kneighbors(tfidf_matrix[idx], n_neighbors=top_n+1)
    except Exception:
        # fallback convert to dense
        vec = tfidf_matrix[idx].toarray()
        distances, indices = nn_model.kneighbors(vec, n_neighbors=top_n+1)

    rec_indices = indices[0][1:]  # exclude itself
    rec_scores = 1 - distances[0][1:]  # convert cosine distance to similarity

    results = df.iloc[rec_indices].copy()
    results['score'] = rec_scores
    cols = [c for c in ['title', 'genres', 'rating', 'year', 'tmdb_id', 'score'] if c in results.columns]
    return results[cols]

# ==================== THEATER & SHOWTIME DATA ====================
def get_theaters_and_showtimes():
    """Mock theater and showtime data - replace with real API"""
    theaters = {
        'PVR Cinemas Phoenix': ['10:00 AM', '01:30 PM', '05:00 PM', '08:30 PM'],
        'INOX Mantri Square': ['11:00 AM', '02:00 PM', '06:00 PM', '09:30 PM'],
        'Cinepolis Royal Meenakshi': ['10:30 AM', '01:00 PM', '04:30 PM', '08:00 PM'],
        'Carnival Cinemas': ['11:30 AM', '03:00 PM', '06:30 PM', '10:00 PM']
    }
    return theaters

def get_available_seats():
    """Generate available seats"""
    rows = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
    seats = []
    for row in rows:
        for num in range(1, 13):
            seats.append(f"{row}{num}")
    return seats

# ==================== BOOKING FUNCTIONS ====================
def save_booking(conn, booking_data):
    """Save booking to database"""
    c = conn.cursor()
    c.execute('''INSERT INTO bookings 
                 (user_name, user_email, movie_title, theater, showtime, seats, booking_date, total_price)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?)''',
              (booking_data['user_name'], booking_data['user_email'], booking_data['movie_title'],
               booking_data['theater'], booking_data['showtime'], booking_data['seats'],
               booking_data['booking_date'], booking_data['total_price']))
    conn.commit()
    return c.lastrowid

def get_user_bookings(conn, email):
    """Retrieve user bookings"""
    query = "SELECT * FROM bookings WHERE user_email = ? ORDER BY booking_date DESC"
    return pd.read_sql_query(query, conn, params=(email,))

# ==================== MAIN APP ====================
def main():
    # Initialize database
    conn = init_db()

    # Load data
    df = load_movie_data()

    # Load recommender artifacts (vectorizer, tfidf_matrix, nn_model)
    try:
        vectorizer, tfidf_matrix, nn_model = load_recommender_artifacts()
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

    # Sidebar navigation
    st.sidebar.title("🎬 CineMatch")
    page = st.sidebar.radio("Navigate", ["🏠 Home", "🎯 Recommendations", "🎟️ Book Tickets", "📋 My Bookings"])

    # ==================== HOME PAGE ====================
    if page == "🏠 Home":
        st.title("🎬 Welcome to CineMatch")
        st.subheader("Your AI-Powered Movie Discovery & Booking Platform")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Movies Available", len(df))
        with col2:
            st.metric("Theaters", len(get_theaters_and_showtimes()))
        with col3:
            try:
                avg_rating = df['rating'].astype(float).mean()
                st.metric("Avg Rating", f"{avg_rating:.1f}⭐")
            except Exception:
                st.metric("Avg Rating", "N/A")

        st.markdown("---")
        st.subheader("🔥 Featured Movies")

        # Display top-rated movies
        if 'rating' in df.columns:
            top_movies = df.nlargest(6, 'rating')
        else:
            top_movies = df.head(6)

        cols = st.columns(3)
        for idx, (_, movie) in enumerate(top_movies.iterrows()):
            with cols[idx % 3]:
                poster_url = fetch_movie_poster(movie['tmdb_id'])
                st.image(poster_url, width=200)

                title_display = movie['title'] if 'title' in movie else "Unknown"
                year_display = int(movie['year']) if not pd.isna(movie.get('year', np.nan)) else ""
                st.write(f"**{title_display}** ({year_display})")
                st.write(f"⭐ {movie.get('rating', 'N/A')} | {movie.get('genres', '')}")

    # ==================== RECOMMENDATIONS PAGE ====================
    elif page == "🎯 Recommendations":
        st.title("🎯 Movie Recommendations")
        st.write("Get personalized movie suggestions based on your favorite films!")

        # Movie selection
        selected_movie = st.selectbox("Select a movie you liked:", df['title'].tolist())

        if st.button("Get Recommendations", type="primary"):
            with st.spinner("Finding similar movies..."):
                recommendations = get_recommendations(selected_movie, df, tfidf_matrix, nn_model, top_n=5)

                if recommendations.empty:
                    st.error("Movie not found!")
                else:
                    st.success(f"Because you liked **{selected_movie}**, we recommend:")

                    for _, movie in recommendations.iterrows():
                        with st.container():
                            col1, col2 = st.columns([1, 3])
                            with col1:
                                poster_url = fetch_movie_poster(movie['tmdb_id'])
                                st.image(poster_url, width=150)

                            with col2:
                                st.subheader(movie['title'])
                                st.write(f"**Year:** {int(movie['year']) if not pd.isna(movie.get('year', np.nan)) else 'N/A'}")
                                st.write(f"**Genres:** {movie.get('genres', '')}")
                                st.write(f"**Rating:** ⭐ {movie.get('rating', 'N/A')}/10")
                                if st.button(f"Book {movie['title']}", key=f"book_{movie['title']}"):
                                    st.session_state['selected_movie'] = movie['title']
                                    st.session_state['page'] = "🎟️ Book Tickets"
                                    st.rerun()
                            st.markdown("---")

    # ==================== BOOKING PAGE ====================
    elif page == "🎟️ Book Tickets":
        st.title("🎟️ Book Your Tickets")

        # Movie selection
        if 'selected_movie' in st.session_state:
            selected_movie = st.session_state['selected_movie']
        else:
            selected_movie = st.selectbox("Select Movie:", df['title'].tolist())

        # find movie_info safely
        movie_rows = df[df['title'] == selected_movie]
        if movie_rows.empty:
            st.error("Selected movie not found in dataset.")
            return
        movie_info = movie_rows.iloc[0]

        # Display movie info
        col1, col2 = st.columns([1, 2])
        with col1:
            poster_url = fetch_movie_poster(movie_info['tmdb_id'])
            st.image(poster_url, width=200)

        with col2:
            st.subheader(movie_info['title'])
            st.write(f"**Year:** {int(movie_info['year']) if not pd.isna(movie_info.get('year', np.nan)) else 'N/A'}")
            st.write(f"**Genres:** {movie_info.get('genres', '')}")
            st.write(f"**Rating:** ⭐ {movie_info.get('rating', 'N/A')}/10")
            st.write(f"**Overview:** {movie_info.get('overview', '')}")

        st.markdown("---")

        # Booking form
        theaters = get_theaters_and_showtimes()

        col1, col2 = st.columns(2)
        with col1:
            selected_theater = st.selectbox("Select Theater:", list(theaters.keys()))
        with col2:
            selected_showtime = st.selectbox("Select Showtime:", theaters[selected_theater])

        # Seat selection
        st.subheader("Select Seats")
        available_seats = get_available_seats()

        selected_seats = st.multiselect("Choose your seats:", available_seats, max_selections=10)

        num_seats = len(selected_seats)
        ticket_price = 250  # Price per ticket
        total_price = num_seats * ticket_price

        if num_seats > 0:
            st.info(f"Selected {num_seats} seat(s) | Total: ₹{total_price}")

        # User details
        st.subheader("Your Details")
        col1, col2 = st.columns(2)
        with col1:
            user_name = st.text_input("Full Name:")
        with col2:
            user_email = st.text_input("Email:")

        # Booking button
        if st.button("Confirm Booking", type="primary", disabled=(num_seats == 0 or not user_name or not user_email)):
            booking_data = {
                'user_name': user_name,
                'user_email': user_email,
                'movie_title': selected_movie,
                'theater': selected_theater,
                'showtime': selected_showtime,
                'seats': ', '.join(selected_seats),
                'booking_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'total_price': total_price
            }

            booking_id = save_booking(conn, booking_data)
            st.success(f"✅ Booking Confirmed! Booking ID: #{booking_id}")
            st.balloons()

            # Display booking summary
            st.markdown("---")
            st.subheader("📧 Booking Summary")
            st.write(f"**Movie:** {selected_movie}")
            st.write(f"**Theater:** {selected_theater}")
            st.write(f"**Showtime:** {selected_showtime}")
            st.write(f"**Seats:** {', '.join(selected_seats)}")
            st.write(f"**Total Amount:** ₹{total_price}")
            st.info("📧 Confirmation email sent to " + user_email)

    # ==================== MY BOOKINGS PAGE ====================
    elif page == "📋 My Bookings":
        st.title("📋 My Bookings")

        user_email = st.text_input("Enter your email to view bookings:")

        if user_email:
            bookings = get_user_bookings(conn, user_email)

            if bookings.empty:
                st.info("No bookings found for this email.")
            else:
                st.success(f"Found {len(bookings)} booking(s)")

                for _, booking in bookings.iterrows():
                    with st.expander(f"🎬 {booking['movie_title']} - Booking #{booking['id']}"):
                        col1, col2 = st.columns(2)
                        with col1:
                            st.write(f"**Theater:** {booking['theater']}")
                            st.write(f"**Showtime:** {booking['showtime']}")
                            st.write(f"**Seats:** {booking['seats']}")
                        with col2:
                            st.write(f"**Name:** {booking['user_name']}")
                            st.write(f"**Booking Date:** {booking['booking_date']}")
                            st.write(f"**Total Paid:** ₹{booking['total_price']}")

if __name__ == "__main__":
    # ensure DB connection is available to pages that need it
    conn = init_db()
    main()
