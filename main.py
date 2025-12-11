import numpy as np
import json
import os
import time  # For measuring latency (Speed)
import pandas as pd
from sentence_transformers import SentenceTransformer

class PureVectorDB:
    def __init__(self, name="movie_db"):
        self.name = name
        self.vectors = {}
        self.data = {}
        self.metadata = {}  # Genre store korar jonno
        
        self.file_path_vec = f"{name}_vectors.npy"
        self.file_path_data = f"{name}_data.json"
        self.file_path_meta = f"{name}_meta.json"

    def insert(self, id, vector, content, meta_info):
        self.vectors[id] = vector
        self.data[id] = content
        self.metadata[id] = meta_info 

    def search(self, query_vector, filter_genre=None, top_k=3):
        results = []
        
        # Performance Tracking Start
        start_time = time.time()
        
        for id, vector in self.vectors.items():
            
            # --- FEATURE 1: METADATA FILTERING ---
            if filter_genre is not None:
                current_genre = self.metadata[id].get('genre')
                if current_genre != filter_genre:
                    continue  # Skip jodi genre match na kore
            # -------------------------------------

            # Math (Cosine Similarity)
            dot_product = np.dot(query_vector, vector)
            norm_query = np.linalg.norm(query_vector)
            norm_stored = np.linalg.norm(vector)
            
            # Division by zero handle kora valo, though ekhane dorkar nei usually
            if norm_query == 0 or norm_stored == 0:
                score = 0
            else:
                score = dot_product / (norm_query * norm_stored)
            
            results.append((id, score))
        
        # Sort High to Low
        results.sort(key=lambda x: x[1], reverse=True)
        
        top_results = []
        for i in range(min(top_k, len(results))):
            id, score = results[i]
            genre = self.metadata[id].get('genre', 'Unknown')
            top_results.append((self.data[id], score, genre))
            
        # Performance Tracking End
        end_time = time.time()
        latency = (end_time - start_time) * 1000 # ms
            
        return top_results, latency

    def save_to_disk(self):
        print(f"💾 Saving database to {self.name}...")
        ids = sorted(self.vectors.keys())
        vec_list = [self.vectors[i] for i in ids]
        np.save(self.file_path_vec, np.array(vec_list))
        
        with open(self.file_path_data, 'w') as f:
            json.dump(self.data, f)
            
        with open(self.file_path_meta, 'w') as f:
            json.dump(self.metadata, f)
            
        print("✅ Database & Metadata Saved!")

    def load_from_disk(self):
        if not os.path.exists(self.file_path_vec):
            return False
        
        print(f"📂 Loading database from {self.name}...")
        vec_array = np.load(self.file_path_vec)
        
        with open(self.file_path_data, 'r') as f:
            self.data = json.load(f)
            
        if os.path.exists(self.file_path_meta):
            with open(self.file_path_meta, 'r') as f:
                self.metadata = json.load(f)
        
        self.vectors = {}
        for i, vec in enumerate(vec_array):
            key = str(i)
            if key in self.data:
                self.vectors[key] = vec
        
        print(f"✅ Loaded {len(self.vectors)} movies with genres.")
        return True

# ---------------------------------------------------------
# Application Logic
# ---------------------------------------------------------

model = SentenceTransformer('all-MiniLM-L6-v2')
db = PureVectorDB("movie_db")

# Force Rebuild Check
if os.path.exists("movie_db_vectors.npy"):
    # Optional: Tui chaile eta comment out kore dite parish jodi bar bar build na korte chas
    # print("🔄 Updating DB structure...")
    pass 

if not db.load_from_disk():
    print("⚠️ Building DB from CSV...")
    df = pd.read_csv("movies.csv")
    plots = df['plot'].tolist()
    titles = df['title'].tolist()
    genres = df['genre'].tolist()
    
    print("Generating vectors...")
    vectors = model.encode(plots)
    
    for i in range(len(plots)):
        content = titles[i]
        meta = {"genre": genres[i]}
        db.insert(str(i), vectors[i], content, meta)
        
    db.save_to_disk()

# --- Advanced Search Loop ---
available_genres = ["Sci-Fi", "Action", "Horror", "Romance", "Comedy", "Animation", "Thriller"]

while True:
    print("\n" + "="*50)
    print(f"Available Filters: {available_genres}")
    query = input("🔎 Query (e.g., 'scary space'): ")
    if query.lower() == 'exit': break
    
    # --- THE FIX IS HERE ---
    raw_filter = input("🌪️ Filter by Genre? (Type genre name or hit Enter for None): ")
    
    # 1. Strip spaces (bhul kore space dile)
    # 2. Title case (comedy -> Comedy)
    processed_filter = raw_filter.strip().title()
    
    selected_filter = None
    if processed_filter in available_genres:
        selected_filter = processed_filter
        print(f"✅ Filter Applied: {selected_filter}")
    elif raw_filter != "":
        # Jodi user emon kichu dey ja list e nei
        print(f"⚠️ Warning: '{raw_filter}' genre ta nei. Showing unfiltered results.")
    
    # Search
    query_vec = model.encode([query])[0]
    results, latency = db.search(query_vec, filter_genre=selected_filter, top_k=3)
    
    print(f"\n⚡ Search completed in {latency:.4f} ms")
    print("Results:")
    
    if not results:
        print("❌ No matches found.")
    
    for title, score, genre in results:
        print(f"[{genre}] {title} -- (Match: {score*100:.1f}%)")