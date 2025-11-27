import re
import sys

import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# Data loading

CSV_FILE = "customer_feedback.csv"  
N_CLUSTERS = 3                      # 3 themes


# Text cleaning functions

def clean_text(text: str) -> str:
    """Basic cleaning: lowercase, remove URLs, non-letters, extra spaces."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)          # remove URLs
    text = re.sub(r"[^a-z\s]", " ", text)               # keep only letters and spaces
    text = re.sub(r"\s+", " ", text).strip()            # remove extra spaces
    return text


def preprocess(text: str,
               stop_words,
               lemmatizer: WordNetLemmatizer) -> str:
    """Tokenize, remove stopwords, lemmatize."""
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)


def infer_theme(texts):
    """
    Very simple keyword-based theme detection.
    You can customize this based on your data.
    """
    joined = " ".join(texts).lower()

    if any(w in joined for w in ["damaged", "crushed", "broken",
                                 "torn", "leaked", "scratched"]):
        return "Negative - Shipping/Damage"

    if any(w in joined for w in ["delayed", "delay", "late",
                                 "shipping cost", "courier", "slow"]):
        return "Mixed - Delivery Issues"

    return "Positive - Product Quality"


def main():

    print("Step 1: Loading CSV...")

    try:
        df = pd.read_csv(CSV_FILE)
    except FileNotFoundError:
        print(f"ERROR: CSV file '{CSV_FILE}' not found.")
        print("Make sure the file is in the same folder or update CSV_FILE in the script.")
        sys.exit(1)

    if "feedback" not in df.columns:
        print("ERROR: CSV must contain a column named 'feedback'.")
        print("Current columns:", list(df.columns))
        sys.exit(1)

    # Remove missing feedback rows
    df = df.dropna(subset=["feedback"]).reset_index(drop=True)


    # NLTK setup

    print("Downloading NLTK resources (first run may take a few seconds)...")
    #nltk.download("punkt_tab", quiet=True)
    #nltk.download("punkt", quiet=True)
    #nltk.download("stopwords", quiet=True)
    #nltk.download("wordnet", quiet=True)

    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()


    print("Step 2 & 3: Cleaning and preprocessing text...")

    df["cleaned"] = df["feedback"].apply(clean_text)
    df["processed"] = df["cleaned"].apply(
        lambda t: preprocess(t, stop_words, lemmatizer)
    )


    print("Step 4: Generating embeddings with sentence-transformers...")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    sentences = df["processed"].tolist()
    embeddings = model.encode(sentences, show_progress_bar=True)


    print("Step 5: Clustering with K-Means...")

    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(embeddings)
    


    print("\nStep 6: Cluster analysis\n")

    for c in sorted(df["cluster"].unique()):
        cluster_texts = df[df["cluster"] == c]["feedback"].tolist()
        theme = infer_theme(cluster_texts)
        print(f"Cluster {c} ({theme}):")
        for t in cluster_texts:
            print("  •", t)
        print()


    print("Step 7: Creating 2D visualization (PCA)...")

    pca = PCA(n_components=2)
    coords = pca.fit_transform(embeddings)

    plt.figure(figsize=(6, 5))
    scatter = plt.scatter(coords[:, 0], coords[:, 1], c=df["cluster"])
    plt.title("Customer Feedback Clusters")
    plt.xlabel("PC1")
    plt.ylabel("PC2")

    for i, (x, y) in enumerate(coords):
        plt.text(x + 0.01, y + 0.01, str(df.loc[i, "cluster"]), fontsize=8)

    plt.tight_layout()
    plt.show()

    print("Done!")

if __name__ == "__main__":
    main()