import streamlit as st
import numpy as np

# ────────────────────────────────────────────────────────────
# 1. DATA CONFIGURATION & DEFINITIONS (from your source)
# ────────────────────────────────────────────────────────────

MOVIES = {
    1:  {"title": "The Dark Knight",        "genres": ["Action","Crime","Drama"],     "year": 2008, "rating": 9.0},
    2:  {"title": "Inception",              "genres": ["Sci-Fi","Thriller","Action"], "year": 2010, "rating": 8.8},
    3:  {"title": "Interstellar",           "genres": ["Sci-Fi","Drama","Adventure"], "year": 2014, "rating": 8.6},
    4:  {"title": "The Godfather",          "genres": ["Crime","Drama"],              "year": 1972, "rating": 9.2},
    5:  {"title": "Pulp Fiction",           "genres": ["Crime","Drama","Thriller"],   "year": 1994, "rating": 8.9},
    6:  {"title": "The Matrix",              "genres": ["Action","Sci-Fi"],            "year": 1999, "rating": 8.7},
    7:  {"title": "Goodfellas",             "genres": ["Crime","Drama","Biography"],  "year": 1990, "rating": 8.7},
    8:  {"title": "The Shawshank Redemption", "genres": ["Drama"],                      "year": 1994, "rating": 9.3},
    9:  {"title": "Fight Club",              "genres": ["Drama","Thriller"],           "year": 1999, "rating": 8.8},
    10: {"title": "Avengers: Endgame",       "genres": ["Action","Adventure","Sci-Fi"],"year": 2019, "rating": 8.4},
    11: {"title": "Parasite",                "genres": ["Drama","Thriller","Comedy"],  "year": 2019, "rating": 8.5},
    12: {"title": "La La Land",              "genres": ["Drama","Romance","Music"],    "year": 2016, "rating": 8.0},
    13: {"title": "The Silence of the Lambs","genres": ["Thriller","Crime"],           "year": 1991, "rating": 8.6},
    14: {"title": "Schindler's List",       "genres": ["Drama","History","Biography"],"year": 1993, "rating": 8.9},
    15: {"title": "Blade Runner 2049",      "genres": ["Sci-Fi","Drama","Thriller"],  "year": 2017, "rating": 8.0},
}

BOOKS = {
    1:  {"title": "To Kill a Mockingbird",  "genres": ["Classic","Drama","Legal"],    "author": "Harper Lee",      "rating": 4.3},
    2:  {"title": "1984",                   "genres": ["Dystopian","Sci-Fi","Classic"],"author": "George Orwell",  "rating": 4.4},
    3:  {"title": "The Great Gatsby",       "genres": ["Classic","Drama","Romance"],  "author": "F. Scott Fitzgerald","rating": 3.9},
    4:  {"title": "Harry Potter & the Sorcerer's Stone","genres":["Fantasy","Adventure","Magic"],"author":"J.K. Rowling","rating":4.5},
    5:  {"title": "The Hitchhiker's Guide", "genres": ["Sci-Fi","Comedy","Adventure"],"author": "Douglas Adams",  "rating": 4.2},
    6:  {"title": "Dune",                   "genres": ["Sci-Fi","Fantasy","Classic"], "author": "Frank Herbert",   "rating": 4.3},
    7:  {"title": "The Alchemist",          "genres": ["Philosophy","Adventure","Fiction"],"author":"Paulo Coelho","rating": 3.8},
    8:  {"title": "Brave New World",        "genres": ["Dystopian","Sci-Fi","Classic"],"author": "Aldous Huxley", "rating": 4.0},
    9:  {"title": "The Catcher in the Rye","genres": ["Classic","Drama","Coming-of-Age"],"author":"J.D. Salinger","rating":3.8},
    10: {"title": "Lord of the Flies",      "genres": ["Classic","Drama","Thriller"], "author": "William Golding","rating": 3.7},
}

PRODUCTS = {
    1:  {"name": "Sony WH-1000XM5",  "category": "Electronics", "subcategory": "Headphones",  "price": 349, "rating": 4.6},
    2:  {"name": "Apple AirPods Pro","category": "Electronics", "subcategory": "Headphones",  "price": 249, "rating": 4.5},
    3:  {"name": "MacBook Pro 14\"", "category": "Electronics", "subcategory": "Laptops",     "price": 1999,"rating": 4.8},
    4:  {"name": "Dell XPS 15",      "category": "Electronics", "subcategory": "Laptops",     "price": 1799,"rating": 4.6},
    5:  {"name": "Nike Air Max 270", "category": "Fashion",     "subcategory": "Shoes",       "price": 150, "rating": 4.4},
    6:  {"name": "Adidas Ultraboost","category": "Fashion",     "subcategory": "Shoes",       "price": 180, "rating": 4.5},
    7:  {"name": "Kindle Paperwhite","category": "Electronics", "subcategory": "E-Readers",   "price": 139, "rating": 4.6},
    8:  {"name": "iPad Air",         "category": "Electronics", "subcategory": "Tablets",     "price": 599, "rating": 4.7},
    9:  {"name": "Samsung 4K TV 55\"","category":"Electronics",  "subcategory": "TVs",         "price": 799, "rating": 4.5},
    10: {"name": "Instant Pot Duo",  "category": "Home",        "subcategory": "Appliances",  "price": 99,  "rating": 4.6},
}

MOVIE_RATINGS = np.array([
    [5, 4, 4, 0, 0, 3, 0, 5, 0, 2, 0, 0, 3, 4, 3],
    [4, 5, 5, 0, 3, 5, 0, 0, 4, 5, 0, 0, 0, 0, 5],
    [0, 0, 0, 5, 5, 0, 5, 4, 3, 0, 3, 0, 4, 5, 0],
    [3, 0, 4, 4, 4, 0, 4, 5, 5, 0, 4, 0, 5, 5, 4],
    [0, 5, 4, 0, 0, 5, 0, 0, 0, 5, 5, 4, 0, 0, 5],
    [5, 5, 0, 0, 4, 4, 0, 4, 5, 3, 0, 0, 4, 0, 0],
    [0, 0, 5, 5, 5, 0, 5, 5, 0, 0, 0, 0, 0, 5, 4],
], dtype=float)

BOOK_RATINGS = np.array([
    [5, 4, 3, 0, 0, 0, 4, 4, 3, 0],
    [4, 5, 0, 5, 4, 3, 0, 5, 0, 3],
    [0, 0, 5, 4, 5, 5, 0, 0, 4, 4],
    [3, 4, 4, 0, 3, 4, 5, 3, 5, 5],
    [0, 5, 0, 5, 0, 5, 3, 5, 0, 0],
], dtype=float)

PRODUCT_RATINGS = np.array([
    [5, 4, 0, 0, 3, 0, 4, 3, 0, 5],
    [4, 5, 5, 4, 0, 0, 3, 5, 4, 0],
    [0, 0, 4, 5, 5, 5, 0, 0, 3, 4],
    [3, 0, 5, 4, 4, 3, 5, 4, 5, 3],
    [5, 5, 0, 0, 0, 4, 4, 5, 0, 5],
], dtype=float)

USER_NAMES = {
    "movies":   {1:"Alice",2:"Bob",3:"Carol",4:"David",5:"Eva",6:"Frank",7:"Grace"},
    "books":    {1:"Alice",2:"Bob",3:"Carol",4:"David",5:"Eva"},
    "products": {1:"Alice",2:"Bob",3:"Carol",4:"David",5:"Eva"},
}

# ────────────────────────────────────────────────────────────
# 2. CORE ENGINE FUNCTIONS (from your source)
# ────────────────────────────────────────────────────────────

def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom != 0 else 0.0

def _user_similarity_matrix(ratings: np.ndarray) -> np.ndarray:
    n = ratings.shape[0]
    sim = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            sim[i, j] = _cosine_similarity(ratings[i], ratings[j])
    return sim

def _genre_vector(genres_or_cats: list, all_tags: list) -> np.ndarray:
    vec = np.zeros(len(all_tags))
    for tag in genres_or_cats:
        if tag in all_tags:
            vec[all_tags.index(tag)] = 1
    return vec

def collaborative_filter(user_id: int, ratings: np.ndarray, catalog: dict, domain: str, top_n: int = 5) -> list[dict]:
    idx = user_id - 1
    if idx < 0 or idx >= ratings.shape[0]: return []
    sim = _user_similarity_matrix(ratings)
    user_sim = sim[idx]
    user_ratings = ratings[idx]
    unrated = np.where(user_ratings == 0)[0]
    if len(unrated) == 0: return []

    scores = {}
    for item_idx in unrated:
        item_id = item_idx + 1
        if item_id not in catalog: continue
        rated_by_others = np.where(ratings[:, item_idx] > 0)[0]
        if len(rated_by_others) == 0: continue
        weights = user_sim[rated_by_others]
        item_ratings = ratings[rated_by_others, item_idx]
        denom = np.sum(np.abs(weights))
        if denom == 0: continue
        scores[item_id] = float(np.dot(weights, item_ratings) / denom)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    results = []
    for item_id, score in ranked:
        entry = {"id": item_id, "predicted_rating": round(score, 2)}
        if domain == "movies":
            entry.update({"title": catalog[item_id]["title"], "genres": catalog[item_id]["genres"]})
        elif domain == "books":
            entry.update({"title": catalog[item_id]["title"], "author": catalog[item_id]["author"]})
        else:
            entry.update({"name": catalog[item_id]["name"], "category": catalog[item_id]["category"]})
        results.append(entry)
    return results

def content_based_filter(item_id: int, catalog: dict, domain: str, top_n: int = 5) -> list[dict]:
    if item_id not in catalog: return []
    if domain == "movies" or domain == "books":
        all_tags = sorted({g for item in catalog.values() for g in item["genres"]})
        def get_tags(item): return item["genres"]
    else:
        all_tags = sorted({item["subcategory"] for item in catalog.values()})
        def get_tags(item): return [item["subcategory"]]

    target_vec = _genre_vector(get_tags(catalog[item_id]), all_tags)
    scores = {}
    for cid, item in catalog.items():
        if cid == item_id: continue
        vec = _genre_vector(get_tags(item), all_tags)
        sim = _cosine_similarity(target_vec, vec)
        base_rating = item.get("rating", 0)
        scores[cid] = sim * 0.7 + (base_rating / 10) * 0.3

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    results = []
    for cid, score in ranked:
        entry = {"id": cid, "similarity_score": round(score, 3)}
        if domain == "movies":
            entry.update({"title": catalog[cid]["title"], "genres": catalog[cid]["genres"]})
        elif domain == "books":
            entry.update({"title": catalog[cid]["title"], "author": catalog[cid]["author"]})
        else:
            entry.update({"name": catalog[cid]["name"], "price": catalog[cid]["price"], "category": catalog[cid]["category"]})
        results.append(entry)
    return results

def hybrid_recommend(user_id: int, liked_item_id: int, ratings: np.ndarray, catalog: dict, domain: str, top_n: int = 5, cf_weight: float = 0.6, cb_weight: float = 0.4) -> list[dict]:
    cf = collaborative_filter(user_id, ratings, catalog, domain, top_n=top_n * 2)
    cb = content_based_filter(liked_item_id, catalog, domain, top_n=top_n * 2)
    cf_scores = {r["id"]: r["predicted_rating"] / 5 for r in cf}
    cb_scores = {r["id"]: r["similarity_score"] for r in cb}

    all_ids = set(cf_scores) | set(cb_scores)
    blended = {}
    for iid in all_ids:
        blended[iid] = cf_weight * cf_scores.get(iid, 0) + cb_weight * cb_scores.get(iid, 0)

    ranked = sorted(blended.items(), key=lambda x: x[1], reverse=True)[:top_n]
    results = []
    for iid, score in ranked:
        entry = {"id": iid, "hybrid_score": round(score, 3)}
        if domain == "movies":
            entry.update({"title": catalog[iid]["title"], "genres": catalog[iid]["genres"]})
        elif domain == "books":
            entry.update({"title": catalog[iid]["title"], "author": catalog[iid]["author"]})
        else:
            entry.update({"name": catalog[iid]["name"], "category": catalog[iid]["category"]})
        results.append(entry)
    return results

def popular_items(catalog: dict, domain: str, top_n: int = 5) -> list[dict]:
    rated = sorted(catalog.items(), key=lambda x: x[1].get("rating", 0), reverse=True)[:top_n]
    results = []
    for iid, item in rated:
        entry = {"id": iid, "rating": item.get("rating", 0)}
        if domain == "movies" or domain == "books":
            entry["title"] = item["title"]
        else:
            entry["name"] = item["name"]
        results.append(entry)
    return results

# ────────────────────────────────────────────────────────────
# 3. STREAMLIT UI DESIGN
# ────────────────────────────────────────────────────────────

st.set_page_config(page_title="OmniRec Engine", page_icon="🤖", layout="wide")

st.title("🤖 Multi-Domain OmniRec Engine")
st.markdown("An interactive system supporting User Collaborative, Item Content-based, and Hybrid Filtering.")
st.write("---")

# Sidebar settings selectors
st.sidebar.header("🛠️ Engine Dashboard")
domain_choice = st.sidebar.selectbox("Choose Domain", ["🎬 Movies", "📚 Books", "🛍️ Products"])

# Context Mapping based on Domain Selected
if domain_choice == "🎬 Movies":
    domain_key = "movies"
    catalog = MOVIES
    ratings = MOVIE_RATINGS
    item_label_key = "title"
elif domain_choice == "📚 Books":
    domain_key = "books"
    catalog = BOOKS
    ratings = BOOK_RATINGS
    item_label_key = "title"
else:
    domain_key = "products"
    catalog = PRODUCTS
    ratings = PRODUCT_RATINGS
    item_label_key = "name"

# User dictionary inversion mapping (For user-friendly names instead of IDs)
user_map = {name: uid for uid, name in USER_NAMES[domain_key].items()}
item_map = {item_info[item_label_key]: iid for iid, item_info in catalog.items()}

# Method Configuration Setup
algo_choice = st.sidebar.radio(
    "Recommendation Strategy",
    ["Collaborative Filtering", "Content-Based Filtering", "Hybrid Blended Engine", "🔥 Popular Fallback"]
)
top_k = st.sidebar.slider("Number of Recommendations", 1, 10, 5)

# Primary Interaction Window split into layout structures
col_input, col_output = st.columns([1, 2])

with col_input:
    st.subheader("🎯 Configure Criteria")
    recs = []
    method_title = algo_choice

    if algo_choice == "Collaborative Filtering":
        user_name = st.selectbox("Select Target Active User", list(user_map.keys()))
        target_uid = user_map[user_name]
        
        # Display existing user interactions
        user_vector = ratings[target_uid - 1]
        interacted_indices = np.where(user_vector > 0)[0]
        st.info(f"**{user_name}** has already provided profile ratings for **{len(interacted_indices)}** items.")
        
        if st.button("Generate Recommendations"):
            recs = collaborative_filter(target_uid, ratings, catalog, domain_key, top_n=top_k)

    elif algo_choice == "Content-Based Filtering":
        item_name = st.selectbox("Select Anchor Item", list(item_map.keys()))
        target_iid = item_map[item_name]
        
        # Detail features of target
        meta = catalog[target_iid]
        if "genres" in meta:
            st.write(f"🏷️ Attributes: `{', '.join(meta['genres'])}`")
        elif "subcategory" in meta:
            st.write(f"🏷️ Attribute Matrix: `{meta['subcategory']}`")
            
        if st.button("Find Similar Items"):
            recs = content_based_filter(target_iid, catalog, domain_key, top_n=top_k)

    elif algo_choice == "Hybrid Blended Engine":
        user_name = st.selectbox("Target Active User", list(user_map.keys()))
        item_name = st.selectbox("Anchor Preference Item", list(item_map.keys()))
        
        cf_w = st.slider("Collaborative Vector Weight (CF)", 0.0, 1.0, 0.6, 0.1)
        cb_w = 1.0 - cf_w
        st.caption(f"Calculated Content-Based Weight (CB): {cb_w:.1f}")
        
        target_uid = user_map[user_name]
        target_iid = item_map[item_name]
        
        if st.button("Synthesize Hybrid Feed"):
            recs = hybrid_recommend(target_uid, target_iid, ratings, catalog, domain_key, top_n=top_k, cf_weight=cf_w, cb_weight=cb_w)

    elif algo_choice == "🔥 Popular Fallback":
        st.write("Displays the absolute top-voted global items based on baseline catalog score rankings.")
        if st.button("Load Trending Feed"):
            recs = popular_items(catalog, domain_key, top_n=top_k)

with col_output:
    st.subheader("🚀 Recommendation Output Pipeline")
    
    if recs:
        for idx, rec in enumerate(recs, 1):
            with st.container():
                # Extract Display Title or Label 
                display_name = rec.get("title", rec.get("name", "Unknown Item"))
                
                # Dynamic metadata calculation
                if "predicted_rating" in rec:
                    val, label = rec["predicted_rating"], "Predicted Score"
                    norm_val = val / 5.0
                elif "hybrid_score" in rec:
                    val, label = rec["hybrid_score"], "Blended Hybrid Index"
                    norm_val = val  # already normalized to 1.0 bounds in engine code
                elif "similarity_score" in rec:
                    val, label = rec["similarity_score"], "Content Match Similarity"
                    norm_val = val
                else:
                    val, label = rec.get("rating", 0), "Global Catalog Rating"
                    norm_val = val / 10.0 if domain_key == "movies" else val / 5.0

                # Formulate structural rendering columns
                c1, c2 = st.columns([3, 2])
                with c1:
                    st.markdown(f"#### **{idx}. {display_name}**")
                    if "genres" in rec:
                        st.caption(f"🎭 Genres: {', '.join(rec['genres'])}")
                    elif "author" in rec:
                        st.caption(f"✍️ Author: {rec['author']}")
                    elif "category" in rec:
                        st.caption(f"📁 Category: {rec['category']}")
                
                with c2:
                    st.metric(label=label, value=f"{val}")
                    st.progress(min(max(float(norm_val), 0.0), 1.0))
                
                st.write("---")
    else:
        st.warning("Awaiting pipeline generation trigger. Adjust configuration attributes and select Generate.")