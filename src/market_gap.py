"""
src/market_gap.py
Integriert textuelle Sentiment-Analyse mit dichtebasiertem DBSCAN-Clustering, 
um unterversorgte Marktnischen (Market Gaps) aufzudecken.
"""

import pandas as pd
import numpy as np
from textblob import TextBlob
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
import os

def extract_sentiment(text: str) -> float:
    """
    Berechnet die Polarität des Textes im Intervall [-1.0 (negativ), 1.0 (positiv)].
    Für den produktiven Einsatz auf größeren Datensätzen können Transformer-Modelle 
    (BERT/GPT) integriert werden, um subtilere Trust-Faktoren zu isolieren.
    """
    try:
        # TextBlob nutzt ein etabliertes Lexikon für unmittelbare, ressourcenschonende Analysen
        return TextBlob(str(text)).sentiment.polarity
    except Exception:
        return 0.0

def execute_market_gap_analysis():
    """
    Führt Sentiment-Klassifikationen durch und clustert den Markt, um Nischen zu finden.
    
    Interview-Tipp: Warum DBSCAN statt K-Means? 
    K-Means erzwingt, dass jeder Datenpunkt einem Cluster (Marktsegment) zugeordnet wird. 
    Dadurch verschwinden wertvolle Outlier in der Masse. DBSCAN ist dichtebasiert und weist 
    isolierten, untypischen Datenpunkten das Label '-1' (Noise) zu. 
    Im strategischen Kontext sind Punkte mit dem Label '-1' (geringe Konkurrenzdichte), 
    die gleichzeitig ein hohes Sentiment (> 0.4) aufweisen, unsere "Sweet Spots" für 
    die Platzierung neuer Produkte.
    """
    print("Starte Sentiment-Analyse der unstrukturierten Kundenrezensionen...")
    df = pd.read_csv('data/pricing_insights.csv')
    
    # Extraktion der textuellen Polarität
    df['sentiment_polarity'] = df['review_text'].apply(extract_sentiment)
    
    # Konstruktion des Feature-Raums für das Clustering
    # Wir suchen Lücken in der Preis-Leistungs-Wahrnehmung
    features = ['final_price', 'sentiment_polarity', 'rating']
    X = df[features].copy()
    
    # Standardisierung ist für distanzbasierte Algorithmen (DBSCAN) zwingend erforderlich
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print("Trainiere DBSCAN Clustering-Modell...")
    # eps = Maximaler Abstand zwischen zwei Punkten in einer Nachbarschaft
    # min_samples = Minimale Anzahl an Punkten zur Definition eines dichten Clusters
    dbscan = DBSCAN(eps=0.55, min_samples=6)
    df['cluster_label'] = dbscan.fit_predict(X_scaled)
    
    # Identifikation der strategischen Marktlücken
    # Definition "Market Gap": Algorithmus deklariert Punkt als Noise (-1) UND Sentiment ist stark positiv
    df['is_market_gap'] = np.where(
        (df['cluster_label'] == -1) & (df['sentiment_polarity'] > 0.35), 
        True, 
        False
    )
    
    gaps = df[df['is_market_gap']]
    print(f"Analyse abgeschlossen. {len(gaps)} hochprofitable Marktlücken (Sweet Spots) detektiert.")
    
    df.to_csv('data/market_radar_final.csv', index=False)
    print("Ergebnisse für die finale Dashboard-Integration in data/market_radar_final.csv gespeichert.")

if __name__ == "__main__":
    execute_market_gap_analysis()