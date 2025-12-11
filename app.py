import streamlit as st
import numpy as np
import json
import os
import time
import pandas as pd
from sentence_transformers import SentenceTransformer
import plotly.express as px
from sklearn.decomposition import PCA

# ==========================================
# 1. CORE LOGIC (Backend)
# ==========================================

@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

class PureVectorDB:
    def __init__(self, name="movie_db"):
        self.name = name
        self.vectors = {}
        self.data = {}
        self.metadata = {}
        self.file_path_vec = f"{name}_vectors.npy"
        self.file_path_data = f"{name}_data.json"
        self.file_path_meta = f"{name}_meta.json"

    def insert(self, id, vector, content, meta_info):
        self.vectors[id] = vector
        self.data[id] = content
        self.metadata[id] = meta_info

    def search(self, query_vector, filter_genre=None, top_k=5):
        results = []
        start_time = time.time()
        
        for id, vector in self.vectors.items():
            if filter_genre and filter_genre != "All":
                if self.metadata[id].get('genre') != filter_genre:
                    continue

            dot_product = np.dot(query_vector, vector)
            norm_query = np.linalg.norm(query_vector)
            norm_stored = np.linalg.norm(vector)
            
            score = 0 if (norm_query == 0 or norm_stored == 0) else dot_product / (norm_query * norm_stored)
            results.append((id, score))
        
        results.sort(key=lambda x: x[1], reverse=True)
        
        top_results = []
        for i in range(min(top_k, len(results))):
            id, score = results[i]
            genre = self.metadata[id].get('genre', 'Unknown')
            top_results.append((id, self.data[id], score, genre))
            
        latency = (time.time() - start_time) * 1000
        return top_results, latency

    def get_vector_by_id(self, id):
        """Feature: Find Similar button er jonno vector fetch kora"""
        return self.vectors.get(id)

    def save_to_disk(self):
        ids = sorted(self.vectors.keys())
        vec_list = [self.vectors[i] for i in ids]
        np.save(self.file_path_vec, np.array(vec_list))
        with open(self.file_path_data, 'w') as f: json.dump(self.data, f)
        with open(self.file_path_meta, 'w') as f: json.dump(self.metadata, f)

    def load_from_disk(self):
        if not os.path.exists(self.file_path_vec): return False
        vec_array = np.load(self.file_path_vec)
        with open(self.file_path_data, 'r') as f: self.data = json.load(f)
        if os.path.exists(self.file_path_meta):
            with open(self.file_path_meta, 'r') as f: self.metadata = json.load(f)
        
        self.vectors = {}
        for i, vec in enumerate(vec_array):
            key = str(i)
            if key in self.data: self.vectors[key] = vec
        return True
    
    def get_all_data(self):
        ids = sorted(self.vectors.keys())
        vectors = [self.vectors[i] for i in ids]
        titles = [self.data[i] for i in ids]
        genres = [self.metadata[i].get('genre', 'Unknown') for i in ids]
        return np.array(vectors), titles, genres

@st.cache_resource
def initialize_db():
    db = PureVectorDB("movie_db")
    model = load_model()
    if not db.load_from_disk():
        if os.path.exists("movies.csv"):
            df = pd.read_csv("movies.csv")
            plots = df['plot'].tolist()
            titles = df['title'].tolist()
            genres = df['genre'].tolist()
            vectors = model.encode(plots)
            for i in range(len(plots)):
                db.insert(str(i), vectors[i], titles[i], {"genre": genres[i]})
            db.save_to_disk()
    return db

# ==========================================
# 2. THE UI (Frontend)
# ==========================================

st.set_page_config(page_title="AI Movie Brain", page_icon="🧠", layout="wide")

st.markdown("""
<style>
    .stButton>button { width: 100%; border-radius: 5px; }
    .metric-card { background-color: #0e1117; padding: 15px; border-radius: 10px; border: 1px solid #30333d; margin-bottom: 20px;}
    .big-font { font-size:20px !important; }
</style>
""", unsafe_allow_html=True)

# Initialize
db = initialize_db()
model = load_model()

# --- SESSION STATE (Memory) ---
if 'search_query' not in st.session_state:
    st.session_state.search_query = ""
if 'trigger_search' not in st.session_state:
    st.session_state.trigger_search = False

# --- SIDEBAR ---
with st.sidebar:
    st.title("⚙️ Control Panel")
    st.caption(f"Loaded {len(db.vectors)} movies into Neural Memory.")
    
    st.divider()
    st.subheader("➕ Add to Knowledge Base")
    with st.form("add_movie_form"):
        new_title = st.text_input("Title")
        new_genre = st.selectbox("Genre", ["Sci-Fi", "Action", "Horror", "Comedy", "Romance", "Thriller", "Animation"])
        new_plot = st.text_area("Plot")
        if st.form_submit_button("Inject Memory"):
            if new_title and new_plot:
                new_id = str(len(db.vectors))
                vector = model.encode([new_plot])[0]
                db.insert(new_id, vector, new_title, {"genre": new_genre})
                db.save_to_disk()
                st.success(f"Added '{new_title}'!")
                time.sleep(1)
                st.rerun()

# --- MAIN PAGE ---
st.title("🧠 AI Semantic Recommendation Engine")

# Tabs
tab1, tab2, tab3 = st.tabs(["🔍 Search & Recommend", "🌌 Neural Map (God Mode)", "📊 Data Analytics"])

# --- TAB 1: SEARCH & RECOMMEND ---
with tab1:
    col1, col2, col3 = st.columns([3, 1, 1])
    with col1:
        query = st.text_input("Describe a vibe...", value=st.session_state.search_query, placeholder="e.g. A sad story about space")
    with col2:
        genre_filter = st.selectbox("Filter", ["All", "Sci-Fi", "Action", "Horror", "Comedy", "Romance", "Thriller", "Animation"])
    with col3:
        st.write("")
        st.write("")
        if st.button("🚀 Search", type="primary"):
            st.session_state.trigger_search = True

    # Search Logic
    if st.session_state.trigger_search or query:
        query_vec = model.encode([query])[0]
        results, latency = db.search(query_vec, filter_genre=genre_filter if genre_filter != "All" else None)
        
        # Metrics Display
        st.markdown(f"""
        <div class="metric-card">
            <b>⚡ Neural Inference Speed:</b> <span style="color: #00ff00;">{latency:.4f} ms</span> | 
            <b>Matches Found:</b> {len(results)}
        </div>
        """, unsafe_allow_html=True)
        
        if not results:
            st.warning("No matches found in neural memory.")
        else:
            # --- NEW FEATURE: PREPARE DATA FOR DOWNLOAD ---
            # Amra result gulo ke ekta list e store korchi jate CSV banano jay
            download_data = []
            
            for id, title, score, genre in results:
                # Store for CSV
                download_data.append({
                    "Movie Title": title,
                    "Genre": genre,
                    "Match Confidence": f"{score*100:.2f}%",
                    "ID": id
                })
                
                # UI Display (Jemon chilo)
                with st.container():
                    c1, c2, c3 = st.columns([1, 4, 1.5])
                    with c1:
                        st.metric(label="Match", value=f"{score*100:.0f}%")
                    with c2:
                        st.subheader(f"{title}")
                        st.caption(f"Genre: {genre}")
                        st.progress(float(score))
                    with c3:
                        st.write("")
                        if st.button(f"🔄 Find Similar", key=f"btn_{id}"):
                            st.session_state.search_query = title
                            st.session_state.trigger_search = True
                            st.rerun()
                st.divider()

            # --- NEW FEATURE: DOWNLOAD BUTTON ---
            # List theke DataFrame banacchi
            df_download = pd.DataFrame(download_data)
            csv = df_download.to_csv(index=False).encode('utf-8')
            
            st.download_button(
                label="📥 Download Search Report (CSV)",
                data=csv,
                file_name=f"search_results_{int(time.time())}.csv",
                mime="text/csv",
            )
# --- TAB 2: VISUALIZATION ---
with tab2:
    st.subheader("🌌 Visualizing the Latent Space")
    if len(db.vectors) > 3:
        vectors, titles, genres = db.get_all_data()
        pca = PCA(n_components=2)
        vecs_2d = pca.fit_transform(vectors)
        df_viz = pd.DataFrame({'x': vecs_2d[:, 0], 'y': vecs_2d[:, 1], 'Title': titles, 'Genre': genres})
        fig = px.scatter(df_viz, x='x', y='y', color='Genre', hover_data=['Title'], title="Cluster Map", template="plotly_dark", size_max=12)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Need more data points to visualize clusters.")

# --- TAB 3: ANALYTICS (NEW) ---
with tab3:
    st.subheader("📊 Database Analytics")
    if len(db.vectors) > 0:
        _, _, genres = db.get_all_data()
        df_analytics = pd.DataFrame({"Genre": genres})
        
        c1, c2 = st.columns(2)
        with c1:
            st.write("Genre Distribution")
            fig_pie = px.pie(df_analytics, names='Genre', hole=0.4, template="plotly_dark")
            st.plotly_chart(fig_pie, use_container_width=True)
        with c2:
            st.write("Total Movies Count")
            st.metric(label="Movies", value=len(db.vectors), delta=f"+{len(db.vectors)} Added")
            st.info("This dashboard tracks the distribution of semantic data in real-time.")
    else:
        st.info("Database is empty.")