# 🎬 AI Semantic Search Engine (Built from Scratch)

> A high-performance, in-memory Vector Database and Search Engine built purely with **NumPy** and **Python**. No external vector stores (Pinecone/ChromaDB) were used.

![Project Demo](https://via.placeholder.com/800x400?text=Place+Your+Streamlit+Screenshot+Here)
*(Add your screenshot here)*

## 🚀 Key Features
- **🧠 Custom Vector Search Logic:** Implemented **Cosine Similarity** matrix operations manually using NumPy.
- **⚡ Sub-Millisecond Latency:** Optimized search algorithms achieving **<1ms** inference speed.
- **🔍 Hybrid Filtering:** Supports semantic search combined with strict metadata (Genre) filtering.
- **🌌 Visualization (God Mode):** interactive 2D visualization of high-dimensional vector space using **PCA (Principal Component Analysis)**.
- **➕ Dynamic Updates:** Real-time insertion of new data points without re-indexing the entire database.

## 🛠️ Tech Stack
- **Core Logic:** Python, NumPy, Pandas, Scikit-Learn
- **ML Model:** `all-MiniLM-L6-v2` (Sentence-Transformers)
- **Visualization:** Plotly, PCA
- **Frontend:** Streamlit

## 🔧 How It Works
1. **Embedding:** Converts text queries into 384-dimensional vectors.
2. **Indexing:** Stores vectors in a specialized in-memory dictionary structure.
3. **Retrieval:** Calculates the angle (Cosine Similarity) between the query vector and stored vectors.
4. **Ranking:** Sorts results by proximity score and applies metadata filters.

## 🏃‍♂️ How to Run
```bash
# 1. Clone the repo
git clone [https://github.com/YOUR_USERNAME/Semantic-Vector-Search-Engine.git](https://github.com/YOUR_USERNAME/Semantic-Vector-Search-Engine.git)

# 2. Install dependencies
pip install numpy pandas sentence-transformers streamlit plotly scikit-learn

# 3. Run the App
python -m streamlit run app.py

## 📈 Performance

- **Average Latency:** ~0.7ms on standard CPU.
    
- **Accuracy:** Handles semantic nuances (e.g., "Cook" matches "Chef") effectively.
    
