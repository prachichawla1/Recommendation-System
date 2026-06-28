"""
Recommendation System using Collaborative Filtering & Content-Based Filtering
Supports Movies, Books, and Products
"""

import numpy as np
import json
from typing import Optional


# ─────────────────────────── DATA ───────────────────────────

MOVIES = {
    1:  {"title": "The Dark Knight",        "genres": ["Action","Crime","Drama"],     "year": 2008, "rating": 9.0},
    2:  {"title": "Inception",              "genres": ["Sci-Fi","Thriller","Action"], "year": 2010, "rating": 8.8},
    3:  {"title": "Interstellar",           "genres": ["Sci-Fi","Drama","Adventure"], "year": 2014, "rating": 8.6},
    4:  {"title": "The Godfather",          "genres": ["Crime","Drama"],              "year": 1972, "rating": 9.2},
    5:  {"title": "Pulp Fiction",           "genres": ["Crime","Drama","Thriller"],   "year": 1994, "rating": 8.9},
    6:  {"title": "The Matrix",             "genres": ["Action","Sci-Fi"],            "year": 1999, "rating": 8.7},
    7:  {"title": "Goodfellas",             "genres": ["Crime","Drama","Biography"],  "year": 1990, "rating": 8.7},
    8:  {"title": "The Shawshank Redemption", "genres": ["Drama"],                     "year": 1994, "rating": 9.3},
    9:  {"title": "Fight Club",              "genres": ["Drama","Thriller"],           "year": 1999, "rating": 8.8},
    10: {"title": "Avengers: Endgame",       "genres": ["Action","Adventure","Sci-Fi"],"year": 2019, "rating": 8.4},
    11: {"title": "Parasite",                "genres": ["Drama","Thriller","Comedy"],  "year": 2019, "rating": 8.5},
    12: {"title": "La La Land",              "genres": ["Drama","Romance","Music"],    "year": 2016, "rating": 8.0},
    13: {"title": "The Silence of the Lambs","genres": ["Thriller","Crime"],           "year": 1991, "rating": 8.6},
    14: {"title": "Schindler's List",       "genres": ["Drama","History","Biography"],"year": 1993, "rating": 8.9},
    15: {"title": "Blade Runner 2049",      "genres": ["Sci-Fi","Drama","Thriller"],  "year": 2017, "rating": 8.0},
}

# Fix data entries that accidentally used list-as-key
for mid in [8, 13]:
    genres_val = MOVIES[mid].get("genres", [])
    if isinstance(genres_val, list) and len(genres_val) > 1 and genres_val[0] == "genres":
        MOVIES[mid]["genres"] = genres_val[1:]

MOVIES[8]["genres"]  = ["Drama"]
MOVIES[13]["genres"] = ["Thriller", "Crime"]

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
for bid in [4]:
    BOOKS[bid]["genres"] = ["Fantasy","Adventure","Magic"]

PRODUCTS = {
    1:  {"name": "Sony WH-1000XM5",  "category": "Electronics", "subcategory": "Headphones",  "price": 349, "rating": 4.6},
    2:  {"name": "Apple AirPods Pro","category": "Electronics", "subcategory": "Headphones",  "price": 249, "rating": 4.5},
    3:  {"name": "MacBook Pro 14\"", "category": "Electronics", "subcategory": "Laptops",     "price": 1999,"rating": 4.8},
    4:  {"name": "Dell XPS 15",      "category": "Electronics", "subcategory": "Laptops",     "price": 1799,"rating": 4.6},
    5:  {"name": "Nike Air Max 270", "category": "Fashion",     "subcategory": "Shoes",       "price": 150, "rating": 4.4},
    6:  {"name": "Adidas Ultraboost","category": "Fashion",     "subcategory": "Shoes",       "price": 180, "rating": 4.5},
    7:  {"name": "Kindle Paperwhite","category": "Electronics", "subcategory": "E-Readers",   "price": 139, "rating": 4.6},
    8:  {"name": "iPad Air",         "category": "Electronics", "subcategory": "Tablets",     "price": 599, "rating": 4.7},
    9:  {"name": "Samsung 4K TV 55\"","category":"Electronics",  "subcategory": "TVs",        "price": 799, "rating": 4.5},
    10: {"name": "Instant Pot Duo",  "category": "Home",        "subcategory": "Appliances",  "price": 99,  "rating": 4.6},
}

# User–item rating matrices (rows = users, cols = items; 0 = not rated)
MOVIE_RATINGS = np.array([
    [5, 4, 4, 0, 0, 3, 0, 5, 0, 2, 0, 0, 3, 4, 3],  # User 1
    [4, 5, 5, 0, 3, 5, 0, 0, 4, 5, 0, 0, 0, 0, 5],  # User 2
    [0, 0, 0, 5, 5, 0, 5, 4, 3, 0, 3, 0, 4, 5, 0],  # User 3
    [3, 0, 4, 4, 4, 0, 4, 5, 5, 0, 4, 0, 5, 5, 4],  # User 4
    [0, 5, 4, 0, 0, 5, 0, 0, 0, 5, 5, 4, 0, 0, 5],  # User 5
    [5, 5, 0, 0, 4, 4, 0, 4, 5, 3, 0, 0, 4, 0, 0],  # User 6
    [0, 0, 5, 5, 5, 0, 5, 5, 0, 0, 0, 0, 0, 5, 4],  # User 7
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


# ─────────────────────────── HELPERS ────────────────────────

def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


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


# ─────────────────────── COLLABORATIVE FILTERING ────────────

def collaborative_filter(
    user_id: int,
    ratings: np.ndarray,
    catalog: dict,
    domain: str,
    top_n: int = 5,
) -> list[dict]:
    """User-based collaborative filtering."""
    idx = user_id - 1
    if idx < 0 or idx >= ratings.shape[0]:
        return []

    sim = _user_similarity_matrix(ratings)
    user_sim = sim[idx]
    user_ratings = ratings[idx]

    # Items the user hasn't rated
    unrated = np.where(user_ratings == 0)[0]
    if len(unrated) == 0:
        return []

    scores = {}
    for item_idx in unrated:
        item_id = item_idx + 1
        if item_id not in catalog:
            continue
        rated_by_others = np.where(ratings[:, item_idx] > 0)[0]
        if len(rated_by_others) == 0:
            continue
        weights = user_sim[rated_by_others]
        item_ratings = ratings[rated_by_others, item_idx]
        denom = np.sum(np.abs(weights))
        if denom == 0:
            continue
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


# ─────────────────────── CONTENT-BASED FILTERING ────────────

def content_based_filter(
    item_id: int,
    catalog: dict,
    domain: str,
    top_n: int = 5,
) -> list[dict]:
    """Content-based filtering using genre/category vectors."""
    if item_id not in catalog:
        return []

    if domain == "movies":
        all_tags = sorted({g for item in catalog.values() for g in item["genres"]})
        def get_tags(item): return item["genres"]
    elif domain == "books":
        all_tags = sorted({g for item in catalog.values() for g in item["genres"]})
        def get_tags(item): return item["genres"]
    else:
        all_tags = sorted({item["subcategory"] for item in catalog.values()})
        def get_tags(item): return [item["subcategory"]]

    target_vec = _genre_vector(get_tags(catalog[item_id]), all_tags)

    scores = {}
    for cid, item in catalog.items():
        if cid == item_id:
            continue
        vec = _genre_vector(get_tags(item), all_tags)
        sim = _cosine_similarity(target_vec, vec)
        # boost by catalog rating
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
            entry.update({"name": catalog[cid]["name"], "price": catalog[cid]["price"]})
        results.append(entry)
    return results


# ──────────────────────── HYBRID ENGINE ─────────────────────

def hybrid_recommend(
    user_id: int,
    liked_item_id: int,
    ratings: np.ndarray,
    catalog: dict,
    domain: str,
    top_n: int = 5,
    cf_weight: float = 0.6,
    cb_weight: float = 0.4,
) -> list[dict]:
    """Blend collaborative and content-based scores."""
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


# ──────────────────────── POPULAR ITEMS ─────────────────────

def popular_items(catalog: dict, domain: str, top_n: int = 5) -> list[dict]:
    """Fallback: highest-rated items in catalog."""
    rated = sorted(catalog.items(), key=lambda x: x[1].get("rating", 0), reverse=True)[:top_n]
    results = []
    for iid, item in rated:
        entry = {"id": iid, "rating": item.get("rating", 0)}
        if domain == "movies":
            entry["title"] = item["title"]
        elif domain == "books":
            entry["title"] = item["title"]
        else:
            entry["name"] = item["name"]
        results.append(entry)
    return results


# ──────────────────────── PRETTY PRINT ──────────────────────

def _bar(score: float, max_score: float = 5.0, width: int = 20) -> str:
    filled = int((score / max_score) * width)
    return "█" * filled + "░" * (width - filled)


def _print_section(title: str):
    print(f"\n{'═'*60}")
    print(f"  {title}")
    print(f"{'═'*60}")


def _get_display_score(rec: dict):
    if "predicted_rating" in rec and rec["predicted_rating"]:
        return rec["predicted_rating"], 5.0, "Pred"
    if "hybrid_score" in rec:
        return rec["hybrid_score"] * 5, 5.0, "Match"
    if "similarity_score" in rec:
        return rec["similarity_score"] * 5, 5.0, "Sim"
    return rec.get("rating", 0), 5.0, "Rated"


def _display_movie(rec: dict, i: int):
    score, maxs, label = _get_display_score(rec)
    print(f"  {i}. 🎬  {rec['title']}")
    print(f"      Genres : {', '.join(rec.get('genres', []))}")
    print(f"      {label:5s}  : {_bar(score, maxs)} {score:.1f}/5")


def _display_book(rec: dict, i: int):
    score, maxs, label = _get_display_score(rec)
    print(f"  {i}. 📚  {rec['title']}")
    print(f"      Author : {rec.get('author', '—')}")
    print(f"      {label:5s}  : {_bar(score, maxs)} {score:.1f}/5")


def _display_product(rec: dict, i: int):
    score, maxs, label = _get_display_score(rec)
    name = rec.get("name", "—")
    cat  = rec.get("category", rec.get("subcategory", "—"))
    price = f"  ${rec['price']}" if "price" in rec else ""
    print(f"  {i}. 🛍️  {name}{price}")
    print(f"      Category: {cat}")
    print(f"      {label:5s}   : {_bar(score, maxs)} {score:.1f}/5")


def display_recommendations(recs: list[dict], domain: str, method: str, user_name: str = ""):
    header = f"{'🎬 Movie' if domain=='movies' else '📚 Book' if domain=='books' else '🛍️ Product'} Recommendations"
    if user_name:
        header += f" for {user_name}"
    header += f"  [{method}]"
    _print_section(header)
    if not recs:
        print("  No recommendations found.")
        return
    for i, rec in enumerate(recs, 1):
        if domain == "movies":
            _display_movie(rec, i)
        elif domain == "books":
            _display_book(rec, i)
        else:
            _display_product(rec, i)
        print()


# ──────────────────────────── DEMO ──────────────────────────

def run_demo():
    print("\n" + "╔" + "═"*58 + "╗")
    print("║" + " 🤖  RECOMMENDATION SYSTEM  –  Demo Run ".center(58) + "║")
    print("╚" + "═"*58 + "╝")

    # ── 1. Collaborative Filtering: Movies ──
    user_id = 2
    uname = USER_NAMES["movies"][user_id]
    recs = collaborative_filter(user_id, MOVIE_RATINGS, MOVIES, "movies", top_n=5)
    display_recommendations(recs, "movies", "Collaborative Filtering", uname)

    # ── 2. Content-Based: find movies similar to Inception ──
    source_id = 2   # Inception
    recs = content_based_filter(source_id, MOVIES, "movies", top_n=5)
    _print_section(f"🎬 Movies Similar to \"{MOVIES[source_id]['title']}\"  [Content-Based]")
    for i, rec in enumerate(recs, 1):
        _display_movie(rec, i)
        print()

    # ── 3. Collaborative Filtering: Books ──
    user_id = 1
    uname = USER_NAMES["books"][user_id]
    recs = collaborative_filter(user_id, BOOK_RATINGS, BOOKS, "books", top_n=5)
    display_recommendations(recs, "books", "Collaborative Filtering", uname)

    # ── 4. Content-Based: Books ──
    source_id = 2   # 1984
    recs = content_based_filter(source_id, BOOKS, "books", top_n=5)
    _print_section(f"📚 Books Similar to \"{BOOKS[source_id]['title']}\"  [Content-Based]")
    for i, rec in enumerate(recs, 1):
        _display_book(rec, i)
        print()

    # ── 5. Collaborative Filtering: Products ──
    user_id = 3
    uname = USER_NAMES["products"][user_id]
    recs = collaborative_filter(user_id, PRODUCT_RATINGS, PRODUCTS, "products", top_n=5)
    display_recommendations(recs, "products", "Collaborative Filtering", uname)

    # ── 6. Hybrid: Movies (User 5, liked Inception) ──
    user_id = 5
    liked   = 2
    uname   = USER_NAMES["movies"][user_id]
    recs = hybrid_recommend(user_id, liked, MOVIE_RATINGS, MOVIES, "movies", top_n=5)
    display_recommendations(recs, "movies", f"Hybrid (CF 60% + CB 40%) | liked: {MOVIES[liked]['title']}", uname)

    # ── 7. Popular fallback ──
    _print_section("🔥 Trending Movies  [Popularity-Based]")
    for i, rec in enumerate(popular_items(MOVIES, "movies", 5), 1):
        title = rec["title"]
        rating = rec["rating"]
        print(f"  {i}. 🎬  {title}")
        print(f"      Rating : {_bar(rating, 10)} {rating}/10\n")

    print("═"*60 + "\n  ✅  Demo complete.\n" + "═"*60 + "\n")


if __name__ == "__main__":
    run_demo()