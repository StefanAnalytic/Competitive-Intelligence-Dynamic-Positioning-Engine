"""
src/matching.py
Löst das Record Linkage Problem durch eine hybride Architektur aus dichtbasierten 
Vektor-Embeddings (SentenceTransformers) und lexikalischem Fuzzy-Matching (Levenshtein).
"""

import pandas as pd
import numpy as np
from fuzzywuzzy import fuzz
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import spacy
import os

def preprocess_text_with_spacy(df: pd.DataFrame) -> pd.DataFrame:
    """
    Nutzt spaCy für linguistisches Pre-Processing (Entfernung von Stoppwörtern und Interpunktion).
    """
    print("Lade spaCy Sprachmodell (en_core_web_sm)...")
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        import subprocess
        subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
        nlp = spacy.load("en_core_web_sm")
        
    def clean_string(text: str) -> str:
        doc = nlp(str(text).lower())
        # Behalte nur Tokens, die keine Stoppwörter oder Satzzeichen sind
        cleaned = " ".join([token.text for token in doc if not token.is_stop and not token.is_punct])
        return cleaned
        
    df['clean_name'] = df['product_name'].apply(clean_string)
    return df

def execute_entity_matching():
    """
    Gleicht Konkurrenzprodukte mit dem eigenen Portfolio ab, um exakte Preisvergleiche zu ermöglichen.
    
    Interview-Tipp: Erkläre hier das Problem des 'Record Linkage' und warum das Matching von Texten 
    ein hartes Data-Science-Problem ist. Lexikalische Algorithmen (wie FuzzyWuzzy via Levenshtein) 
    versagen bei Synonymen. Transformer-Modelle erfassen die Semantik, ignorieren aber manchmal 
    harte Produktspezifikationen (wie Modellnummern). Ein hybrider Ansatz aus Cosine Similarity (Vektoren) 
    und Token-Set-Ratio (Levenshtein) liefert State-of-the-Art Präzision für das Portfolio-Matching.
    """
    print("Lade simulierte Marktdaten...")
    df = pd.read_csv('data/raw_market_data.csv')
    df = preprocess_text_with_spacy(df)
    
    print("Initialisiere SentenceTransformer für Vektor-Embeddings...")
    # Nutze ein kompaktes, hochperformantes Modell
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Separation des Portfolios
    our_products = df[df['company'] == 'OurCompany'].reset_index(drop=True)
    competitors = df[df['company']!= 'OurCompany'].reset_index(drop=True)
    
    if our_products.empty or competitors.empty:
        print("Kritischer Fehler: Unzureichende Daten für das Matching.")
        return

    # Generierung der hochdimensionalen Vektoren
    print("Berechne Embeddings und Cosine Similarity...")
    our_embeddings = model.encode(our_products['clean_name'].tolist())
    comp_embeddings = model.encode(competitors['clean_name'].tolist())
    
    # Matrix aller paarweisen Ähnlichkeiten
    cos_sim_matrix = cosine_similarity(comp_embeddings, our_embeddings)
    
    matched_records = []
    
    for idx, comp_row in competitors.iterrows():
        # Finde den Index mit der höchsten semantischen Ähnlichkeit im eigenen Portfolio
        best_idx = np.argmax(cos_sim_matrix[idx])
        semantic_score = cos_sim_matrix[idx][best_idx]
        
        our_match = our_products.iloc[best_idx]
        
        # Berechne zusätzlich die lexikalische Ähnlichkeit via Levenshtein-Distanz
        # token_set_ratio ignoriert die Reihenfolge der Wörter
        lexical_score = fuzz.token_set_ratio(comp_row['clean_name'], our_match['clean_name']) / 100.0
        
        # Hybrider Score: Gewichtung von Semantik und Lexik (70% / 30%)
        hybrid_score = (semantic_score * 0.70) + (lexical_score * 0.30)
        
        matched_records.append({
            'comp_product_id': comp_row['product_id'],
            'comp_company': comp_row['company'],
            'comp_product_name': comp_row['product_name'],
            'comp_price': comp_row['final_price'],
            'matched_our_id': our_match['product_id'],
            'matched_our_name': our_match['product_name'],
            'our_price': our_match['final_price'],
            'match_confidence': round(hybrid_score, 4),
            'price_diff_abs': round(comp_row['final_price'] - our_match['final_price'], 2),
            'price_diff_pct': round((comp_row['final_price'] - our_match['final_price']) / our_match['final_price'] * 100, 2)
        })
        
    results_df = pd.DataFrame(matched_records)
    
    # Strikter Filter: Akzeptiere nur Matches mit hoher Konfidenz
    confidence_threshold = 0.75
    high_conf_matches = results_df[results_df['match_confidence'] >= confidence_threshold]
    
    high_conf_matches.to_csv('data/matched_entities.csv', index=False)
    print(f"Matching abgeschlossen. {len(high_conf_matches)} valide Konkurrenz-Mappings gespeichert unter data/matched_entities.csv.")

if __name__ == "__main__":
    execute_entity_matching()