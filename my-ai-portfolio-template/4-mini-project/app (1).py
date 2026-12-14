import json
import os
import re

import pandas as pd
import streamlit as st
from groq import Groq

st.set_page_config(page_title="MoodFlix", page_icon="🎬", layout="wide")

REQUIRED = {"movie_id", "title", "language", "genres", "year", "rating", "plot"}
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
MOOD_GENRES = {
    "feel-good": ["Comedy", "Family", "Romance"],
    "thrilling": ["Thriller", "Mystery", "Crime", "Action"],
    "adventurous": ["Adventure", "Action", "Fantasy"],
    "thought-provoking": ["Drama", "Mystery", "Sci-Fi"],
    "romantic": ["Romance", "Drama", "Comedy"],
}


def parse_json(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip(), flags=re.I)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("Groq did not return a JSON object.")
    return json.loads(text[start:end + 1])


def get_groq_client():
    key = os.getenv("GROQ_API_KEY")
    try:
        key = key or st.secrets.get("GROQ_API_KEY")
    except Exception:
        pass
    return Groq(api_key=key) if key else None


def ask_groq(client, prompt, max_tokens=1200):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a movie recommendation assistant. Return valid JSON only, without markdown."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
        max_completion_tokens=max_tokens,
    )
    return parse_json(response.choices[0].message.content)


def mood_to_genres(client, mood):
    prompt = (
        f'Map the mood "{mood}" to 3 to 5 common movie genres. '
        f'Return JSON exactly like {json.dumps({"mood": mood, "genres": ["Comedy", "Family"]})}. '
        "Use genre names only, with no explanations."
    )
    data = ask_groq(client, prompt, 250)
    genres = data.get("genres", [])
    if not isinstance(genres, list) or not genres:
        raise ValueError("Invalid mood-to-genre JSON from Groq.")
    return [str(item).strip() for item in genres if str(item).strip()]


def rank_with_groq(client, shortlist, mood, mood_genres, favorite_movies, favorite_genres, favorite_languages):
    movies = []
    for _, row in shortlist.iterrows():
        movies.append({
            "movie_id": str(row["movie_id"]), "title": str(row["title"]),
            "language": str(row["language"]), "genres": str(row["genres"]),
            "year": int(row["year"]), "rating": float(row["rating"]),
            "plot": str(row["plot"]),
        })
    payload = {
        "mood": mood, "mood_genres": mood_genres,
        "favorite_movies": favorite_movies, "favorite_genres": favorite_genres,
        "favorite_languages": favorite_languages, "shortlisted_movies": movies,
    }
    prompt = f'''Rank up to 5 movies from this shortlist. Use only supplied movie_id values.
For every pick, provide a one-line "reason" and a one-line "why_you_may_like_it"
that connects the pick to the user's favourites or preferences. Do not invent titles or IDs.
Return only JSON in this format:
{{"recommendations":[{{"movie_id":"MOV0001","reason":"...","why_you_may_like_it":"..."}}]}}
DATA: {json.dumps(payload, ensure_ascii=False)}'''
    data = ask_groq(client, prompt)
    allowed = set(shortlist["movie_id"].astype(str))
    results, seen = [], set()
    for item in data.get("recommendations", []):
        if not isinstance(item, dict):
            continue
        movie_id = str(item.get("movie_id", ""))
        if movie_id in allowed and movie_id not in seen:
            results.append({
                "movie_id": movie_id,
                "reason": str(item.get("reason", "This movie matches your selected mood.")),
                "why_you_may_like_it": str(item.get("why_you_may_like_it", "Its themes may suit your preferences.")),
            })
            seen.add(movie_id)
    return results[:5]


def fallback_recommendations(shortlist, mood):
    ranked = shortlist.sort_values("rating", ascending=False).head(5)
    return [{
        "movie_id": str(row["movie_id"]),
        "reason": f"Its genres and story are a good match for a {mood} mood.",
        "why_you_may_like_it": "It matches the genre or language preferences used to create your shortlist.",
    } for _, row in ranked.iterrows()]


def split_pipe(value):
    if pd.isna(value):
        return []
    return [part.strip().lower() for part in str(value).split("|") if part.strip()]


def comma_list(value):
    return [part.strip() for part in value.split(",") if part.strip()]


st.title("🎬 MoodFlix")
st.subheader("AI-powered movie recommendations")
st.write("Upload a movie CSV, choose your mood and favourites, and discover your top five picks.")

with st.sidebar:
    st.header("Your preferences")
    mood = st.selectbox("Choose your mood", list(MOOD_GENRES))
    favorite_genres_text = st.text_input("Favourite genres", placeholder="Comedy, Drama, Mystery")
    favorite_languages_text = st.text_input("Preferred languages", placeholder="Tamil, English")
    favorite_movies_text = st.text_input("Favourite movies", placeholder="Movie A, Movie B")
    st.caption("Enter multiple values separated by commas.")

st.markdown("### 1. Upload your CSV")
uploaded_file = st.file_uploader("Choose movies.csv", type=["csv"])
if uploaded_file is None:
    st.info("Upload your CSV file to preview the data and continue.")
    st.stop()

try:
    df = pd.read_csv(uploaded_file)
except pd.errors.EmptyDataError:
    st.error("The uploaded CSV is empty. Please choose a file containing movie records.")
    st.stop()
except Exception as exc:
    st.error(f"Could not read the CSV file: {exc}")
    st.stop()

if df.empty:
    st.error("The CSV contains column headers but no movie records.")
    st.stop()

df.columns = [str(column).strip().lower() for column in df.columns]
missing = sorted(REQUIRED - set(df.columns))
if missing:
    st.error("Invalid movie CSV. Missing required columns: " + ", ".join(missing))
    st.caption("Required: " + ", ".join(sorted(REQUIRED)))
    st.stop()

for column in ["movie_id", "title", "language", "genres", "plot"]:
    df[column] = df[column].fillna("").astype(str).str.strip()
df["year"] = pd.to_numeric(df["year"], errors="coerce")
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
df = df.dropna(subset=["year", "rating"])
df = df[(df["movie_id"] != "") & (df["title"] != "")].copy()
if df.empty:
    st.error("No valid movie rows found. Check movie_id, title, year and rating values.")
    st.stop()

df["year"] = df["year"].astype(int)
df["_genres"] = df["genres"].apply(split_pipe)
df["_language"] = df["language"].str.lower()

st.success(f"CSV uploaded: {len(df)} valid movie records.")
st.markdown("### 2. Preview the dataset")
st.dataframe(
    df[["movie_id", "title", "language", "genres", "year", "rating", "plot"]],
    use_container_width=True, hide_index=True,
)

st.markdown("### 3. Generate recommendations")
st.write("Pandas finds candidates by genre/language overlap. Groq maps your mood to genres, ranks the shortlist and writes personalized explanations.")

if st.button("✨ Get my Top 5 recommendations", type="primary", use_container_width=True):
    client = get_groq_client()
    if client is None:
        st.error("Groq API key not found. Add GROQ_API_KEY to .streamlit/secrets.toml or set it as an environment variable.")
        st.stop()

    favorite_genres = comma_list(favorite_genres_text)
    favorite_languages = comma_list(favorite_languages_text)
    favorite_movies = comma_list(favorite_movies_text)

    with st.spinner("Groq is mapping your mood to genres..."):
        try:
            mood_genres = mood_to_genres(client, mood)
        except Exception as exc:
            st.warning(f"Groq mood mapping failed; using the built-in mapping. Details: {exc}")
            mood_genres = MOOD_GENRES[mood]

    st.markdown("#### Mood-to-genre mapping (JSON)")
    st.json({"mood": mood, "genres": mood_genres})

    wanted_genres = {genre.lower() for genre in mood_genres + favorite_genres}
    wanted_languages = {language.lower() for language in favorite_languages}
    genre_match = df["_genres"].apply(lambda values: bool(set(values) & wanted_genres))
    if wanted_languages:
        language_match = df["_language"].isin(wanted_languages)
        candidate_mask = genre_match & language_match if favorite_genres else genre_match | language_match
    else:
        candidate_mask = genre_match

    shortlist = df[candidate_mask].copy()
    if shortlist.empty:
        mood_set = {genre.lower() for genre in mood_genres}
        shortlist = df[df["_genres"].apply(lambda values: bool(set(values) & mood_set))].copy()
    if shortlist.empty:
        st.warning("No genre matches found. Using all available movies as candidates.")
        shortlist = df.copy()
    shortlist = shortlist.sort_values("rating", ascending=False).head(60)
    st.write(f"**{len(shortlist)} candidate movies** shortlisted with pandas.")

    with st.spinner("Groq is ranking movies and writing your recommendation notes..."):
        try:
            picks = rank_with_groq(
                client, shortlist, mood, mood_genres,
                favorite_movies, favorite_genres, favorite_languages,
            )
            if not picks:
                st.warning("Groq returned no valid movie IDs. Using rating-based ranking instead.")
                picks = fallback_recommendations(shortlist, mood)
        except Exception as exc:
            st.warning(f"Groq ranking was unavailable; using rating-based ranking. Details: {exc}")
            picks = fallback_recommendations(shortlist, mood)

    if not picks:
        st.error("No recommendations could be generated.")
        st.stop()

    movie_lookup = shortlist.drop_duplicates("movie_id").set_index("movie_id")
    st.markdown("## 🍿 Your Top 5 Recommendations")
    for rank, pick in enumerate(picks, start=1):
        movie = movie_lookup.loc[pick["movie_id"]]
        with st.container(border=True):
            poster, details = st.columns([1, 4])
            with poster:
                st.markdown(
                    f'''<div style="height:190px;border-radius:12px;padding:14px;
                    background:linear-gradient(145deg,#202746,#75446f);color:white;
                    display:flex;flex-direction:column;justify-content:space-between;
                    align-items:center;text-align:center;">
                    <div style="font-size:42px">🎞️</div>
                    <div style="font-size:11px;letter-spacing:2px">MOODFLIX PICK</div>
                    <div style="font-size:24px;font-weight:bold">#{rank}</div></div>''',
                    unsafe_allow_html=True,
                )
            with details:
                st.markdown(f"### {movie['title']}")
                st.caption(f"{movie['year']} • {movie['language']} • ⭐ {movie['rating']}/10")
                st.write(f"**Genres:** {movie['genres']}")
                st.write(f"**Why this recommendation:** {pick['reason']}")
                st.write(f"**Why you may like it:** {pick['why_you_may_like_it']}")
                st.write(f"_{movie['plot']}_")

    st.caption("Poster-style cards use a decorative placeholder because the CSV does not include poster image URLs.")
