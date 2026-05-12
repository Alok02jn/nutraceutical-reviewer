import streamlit as st
import pandas as pd
import re
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import os

# --- PAGE CONFIG ---
st.set_page_config(page_title="Nutraceutical Reviewer", page_icon="💊", layout="wide")

# --- DATA: SAFE LIMITS & PATTERNS ---
SAFE_LIMITS = {
    "melatonin": {"limit": 5, "unit": "mg"},
    "magnesium": {"limit": 350, "unit": "mg"},
    "caffeine": {"limit": 400, "unit": "mg"},
    "zinc": {"limit": 40, "unit": "mg"},
    "vitamin d": {"limit": 4000, "unit": "iu"},
}

MARKETING_FLAGS = [
    (r"miracle\s*cure", "Miracle cure claim"),
    (r"fda[\s\-]?approved", "FDA-approved claim (Supplements are not FDA approved)"),
    (r"instant\s*fat\s*loss", "Unrealistic weight loss claim")
]

CATEGORY_MAP = {
    "Sleep Support": ["melatonin", "magnesium", "valerian"],
    "Pre-Workout": ["caffeine", "creatine", "beta-alanine"],
    "Multivitamin": ["vitamin c", "vitamin d", "zinc"],
    "Other": ["magnesium", "omega-3"]
}

# --- DATA LOADING (NIH CSV) ---
@st.cache_data
def load_data():
    if not os.path.exists("nih_supplement_formulations.csv"):
        st.error("CSV file not found! Please ensure 'nih_supplement_formulations.csv' is in the folder.")
        return {}, []
    
    df = pd.read_csv("nih_supplement_formulations.csv")
    df.columns = df.columns.str.strip()
    
    ingredient_info = {}
    nih_corpus = []
    
    for _, row in df.iterrows():
        # Mapping CSV columns: Ensure names match your file
        name = str(row.get("Ingredient", "")).lower().strip()
        claim = str(row.get("Claims", ""))
        category = str(row.get("Ingredient_Category", "General"))
        
        if not name: continue
        
        if name not in ingredient_info:
            ingredient_info[name] = {
                "category": category,
                "description": claim[:200],
                "safe_limit": SAFE_LIMITS.get(name, {"limit": 1000})["limit"],
                "unit": SAFE_LIMITS.get(name, {"unit": "mg"})["unit"]
            }
        
        if len(claim) > 20:
            nih_corpus.append({"ingredient": name, "category": category, "claim": claim[:300]})
            
    return ingredient_info, nih_corpus

ingredient_info, nih_corpus = load_data()

# --- AI MODELS & FAISS ---
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

@st.cache_data
def build_indexes():
    if not ingredient_info: return [], None, None
    
    # Index for Semantic Search
    ing_names = list(ingredient_info.keys())
    ing_texts = [f"{n} {ingredient_info[n]['category']}" for n in ing_names]
    ing_emb = model.encode(ing_texts)
    ing_idx = faiss.IndexFlatL2(ing_emb.shape[1])
    ing_idx.add(np.array(ing_emb).astype("float32"))
    
    # Index for RAG
    corp_texts = [f"{c['ingredient']} {c['claim']}" for c in nih_corpus]
    corp_emb = model.encode(corp_texts)
    corp_idx = faiss.IndexFlatL2(corp_emb.shape[1])
    corp_idx.add(np.array(corp_emb).astype("float32"))
    
    return ing_names, ing_idx, corp_idx

ingredient_names, ingredient_index, corpus_index = build_indexes()

# --- LOGIC FUNCTIONS ---
def parse_ingredients(text):
    parsed = []
    for line in text.split("\n"):
        m = re.match(r"(.+?)\s+(\d+(?:\.\d+)?)\s*(mg|g|mcg|iu)?", line.strip(), re.I)
        if m:
            parsed.append({"ingredient": m.group(1).lower(), "dosage": float(m.group(2)), "unit": m.group(3) or "mg"})
    return parsed

def analyze_risks(parsed_data):
    observations = []
    flags = 0
    for item in parsed_data:
        name = item["ingredient"]
        limit = SAFE_LIMITS.get(name, {"limit": 9999})["limit"]
        if item["dosage"] > limit:
            observations.append({"status": "DANGER", "message": f"⚠️ {name.title()} ({item['dosage']}{item['unit']}) exceeds safe limit of {limit}!"})
            flags += 1
        else:
            observations.append({"status": "SAFE", "message": f"✅ {name.title()} is safe."})
    return observations, flags

def rag_summary(name, category, parsed, obs, flags):
    rating = "Excellent" if flags == 0 else "Fair"
    para1 = f"The {category} formulation '{name}' contains {len(parsed)} ingredients."
    para2 = "Dosage checks indicate " + ("potential safety issues." if flags > 0 else "all ingredients are within range.")
    return para1, para2, f"Overall Rating: {rating}"

def semantic_search(query):
    if not ingredient_index: return []
    q_emb = model.encode([query])
    D, I = ingredient_index.search(np.array(q_emb).astype("float32"), k=3)
    return [ingredient_names[i] for i in I[0] if i < len(ingredient_names)]

# --- MODERN UI ---
st.title("🛡️ Nutraceutical AI Reviewer")
st.markdown("---")

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("1. Input Details")
    p_name = st.text_input("Product Name", "Sleep Max")
    p_cat = st.selectbox("Category", list(CATEGORY_MAP.keys()))
    p_ing = st.text_area("Ingredients (Name Amount Unit)", "Melatonin 10 mg\nMagnesium 200 mg")
    analyze_btn = st.button("Run AI Analysis", use_container_width=True)

with col2:
    if analyze_btn:
        parsed = parse_ingredients(p_ing)
        if not parsed:
            st.error("Could not parse ingredients. Use: 'Name Amount Unit'")
        else:
            obs, flags = analyze_risks(parsed)
            st.metric("Safety Score", f"{max(100 - (flags*30), 10)}/100")
            
            st.subheader("Structured Data")
            st.table(pd.DataFrame(parsed))
            
            p1, p2, p3 = rag_summary(p_name, p_cat, parsed, obs, flags)
            st.info(p1)
            st.info(p2)
            st.success(p3)

st.divider()
st.subheader("🔍 Semantic Ingredient Search")
search_q = st.text_input("Search for goals (e.g., 'help me sleep')")
if search_q:
    results = semantic_search(search_q)
    res_cols = st.columns(len(results) or 1)
    for i, res in enumerate(results):
        res_cols[i].success(res.title())