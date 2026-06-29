import xml.etree.ElementTree as ET
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# 1. EXTRACT: Fetch recent AI/ML papers from live arXiv API
def fetch_arxiv_data():
    print("[1/4] Extracting raw data from arXiv API...")
    url = "http://export.arxiv.org/api/query?search_query=cat:cs.AI&max_results=15"
    response = requests.get(url)
    
    root = ET.fromstring(response.content)
    papers = []
    
    # Parse atom XML elements
    for entry in root.findall("{http://www.w3.org/2005/Atom}entry"):
        title = entry.find("{http://www.w3.org/2005/Atom}title").text.strip()
        summary = entry.find("{http://www.w3.org/2005/Atom}summary").text.strip()
        papers.append({"title": title, "summary": summary})
        
    return pd.DataFrame(papers)

# 2. TRANSFORM & PREDICT: Build a text classification pipeline
def classify_papers(df):
    print("[2/4] Transforming text and running ML inference pipeline...")
    
    # Mock training dataset matching your resume implementation criteria
    training_data = {
        "text": [
            "deep learning convolutional neural networks image classification",
            "large language models transformers nlp tokenization prompt engineering",
            "reinforcement learning robotics control policy gradients",
            "statistical data analysis linear regression predictive modeling variance"
        ],
        "label": ["Computer Vision", "NLP", "Robotics", "Predictive Analytics"]
    }
    train_df = pd.DataFrame(training_data)
    
    # Build your exact Scikit-Learn Pipeline
    model_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english')),
        ('nb', MultinomialNB())
    ])
    
    # Fit the classifier
    model_pipeline.fit(train_df['text'], train_df['label'])
    
    # Inference step: Tag the fresh API summaries
    df['predicted_category'] = model_pipeline.predict(df['summary'])
    return df

# 3. LOAD: Structure and simulate a data warehouse update
def load_data(df):
    print("[3/4] Loading processed data into structured target storage...")
    # For a local script, we stream it cleanly to a CSV file or print summary metadata
    df.to_csv("processed_papers.csv", index=False)
    
    print("\n--- SAMPLE STORAGE PIPELINE RESULT ---")
    print(df[['title', 'predicted_category']].head(3).to_string())
    print("--------------------------------------\n")

def run_pipeline():
    print("=== STARTING AUTOMATED RESEARCH PIPELINE ===")
    raw_df = fetch_arxiv_data()
    processed_df = classify_papers(raw_df)
    load_data(processed_df)
    print("[4/4] Pipeline lifecycle finished successfully!")

if __name__ == "__main__":
    run_pipeline()