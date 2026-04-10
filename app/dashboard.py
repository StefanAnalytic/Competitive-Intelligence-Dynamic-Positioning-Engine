"""
app/dashboard.py
Architektur des interaktiven Streamlit-Dashboards zur Visualisierung der Predictive Analytics, 
Pricing-Leaks und Market Gaps für das Executive Management.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os

# Konfiguration der Präsentationsschicht
st.set_page_config(page_title="Market Intelligence Radar", layout="wide", page_icon="🎯")

@st.cache_data
def load_analytical_artifacts():
    """Läd die präkalkulierten Machine-Learning-Ausgaben aus dem lokalen Datenspeicher."""
    try:
        main_df = pd.read_csv('data/market_radar_final.csv')
        matches_df = pd.read_csv('data/matched_entities.csv')
        features_df = pd.read_csv('data/feature_importance.csv')
        return main_df, matches_df, features_df
    except FileNotFoundError:
        st.error("Datenartefakte fehlen. Bitte führen Sie die Phasen 1 bis 4 initial aus.")
        st.stop()

def render_dashboard():
    """
    Rendert die interaktive Benutzeroberfläche.
    
    Interview-Tipp: Betone, dass Algorithmen keinem Selbstzweck dienen. 
    Das Dashboard abstrahiert komplexe Metriken (RMSE, Levenshtein-Distanz) in 
    verständliche Management-Entscheidungen: "Welche SKU verliert Marge?" und 
    "Wo positionieren wir das nächste Produkt?".
    """
    main_df, matches_df, features_df = load_analytical_artifacts()
    
    st.title("🎯 Competitive Intelligence & Dynamic Positioning Engine")
    st.markdown("Automatisierte Marktanalyse mittels NLP Record Linkage, Hedonischer Regression und DBSCAN Clustering.")
    
    # -------------------------------------------------------------------------
    # Sektion 1: Executive Key Performance Indicators
    # -------------------------------------------------------------------------
    st.header("Global Market Pulse")
    c1, c2, c3, c4 = st.columns(4)
    
    c1.metric("Gesamtmarkt-SKUs", f"{len(main_df):,}")
    
    gap_count = len(main_df[main_df['is_market_gap'] == True])
    c2.metric("Identifizierte Market Gaps", gap_count, "Hohes Sentiment, keine Konkurrenz")
    
    our_avg = main_df[main_df['company'] == 'OurCompany']['final_price'].mean()
    comp_avg = main_df[main_df['company']!= 'OurCompany']['final_price'].mean()
    delta_pct = ((our_avg - comp_avg) / comp_avg) * 100
    c3.metric("Eigenes Preisniveau (Ø)", f"${our_avg:.2f}", f"{delta_pct:.1f}% vs. Wettbewerb", delta_color="inverse")
    
    leaks = len(main_df[(main_df['company'] == 'OurCompany') & (main_df['market_position'].str.contains('Underpriced'))])
    c4.metric("Kritische Margin-Leaks", leaks, "Sofortige Preiskorrektur empfohlen", delta_color="inverse")
    
    st.divider()
    
    # -------------------------------------------------------------------------
    # Sektion 2: Hedonische Preisbewertung & Margin Protection
    # -------------------------------------------------------------------------
    st.header("1. Hedonic Pricing & Margin Protection")
    row1_c1, row1_c2 = st.columns(2)
    
    with row1_c1:
        st.subheader("XGBoost Feature Importance")
        st.markdown("Zeigt den absoluten Informationsgewinn (Gain) technologischer Attribute auf den Marktpreis.")
        fig_imp = px.bar(features_df, x='Importance_Gain', y='Feature', orientation='h', 
                         color='Importance_Gain', color_continuous_scale='Teal')
        fig_imp.update_layout(yaxis={'categoryorder':'total ascending'}, showlegend=False)
        st.plotly_chart(fig_imp, use_container_width=True)
        
    with row1_c2:
        st.subheader("Preis-Elastizität: Marktpreis vs. Intrinsischer Wert")
        st.markdown("Punkte unterhalb der gestrichelten Linie sind unterbepreist (Margin Leak). Punkte oberhalb sind überbepreist.")
        sample_df = main_df.sample(min(800, len(main_df)), random_state=42)
        fig_scatter = px.scatter(sample_df, x='predicted_intrinsic_value', y='final_price', 
                                 color='company', hover_data=['product_name', 'market_position'],
                                 labels={'predicted_intrinsic_value': 'Intrinsischer Modellwert ($)', 'final_price': 'Tatsächlicher Marktpreis ($)'})
        
        # Diagonale für perfekte Bepreisung
        max_val = max(sample_df['final_price'].max(), sample_df['predicted_intrinsic_value'].max())
        fig_scatter.add_shape(type="line", x0=0, y0=0, x1=max_val, y1=max_val, line=dict(color="Red", dash="dash"))
        st.plotly_chart(fig_scatter, use_container_width=True)
        
    st.divider()
    
    # -------------------------------------------------------------------------
    # Sektion 3: Entity Matching (Record Linkage)
    # -------------------------------------------------------------------------
    st.header("2. Competitor Mapping (NLP Record Linkage)")
    st.markdown("Automatisierter Abgleich via SentenceTransformers und Levenshtein-Distanz (Confidence > 0.75).")
    
    display_cols = ['comp_company', 'comp_product_name', 'comp_price', 'matched_our_name', 'our_price', 'price_diff_abs', 'match_confidence']
    st.dataframe(matches_df[display_cols].sort_values(by='match_confidence', ascending=False).head(10), use_container_width=True)
    
    st.divider()
    
    # -------------------------------------------------------------------------
    # Sektion 4: Market Gaps (DBSCAN)
    # -------------------------------------------------------------------------
    st.header("3. Market Gap Detection (Sweet Spots)")
    st.markdown("DBSCAN identifiziert Produkte außerhalb dichter Wettbewerbscluster. Gaps markieren Produkte mit exzellentem Sentiment in unterversorgten Preis-Segmenten.")
    
    fig_gap = px.scatter(main_df, x='final_price', y='sentiment_polarity', 
                         color='is_market_gap', symbol='company',
                         hover_data=['product_name', 'rating'],
                         color_discrete_map={True: '#00cc96', False: '#ab63fa'},
                         labels={'final_price': 'Marktpreis ($)', 'sentiment_polarity': 'Sentiment Polarität (-1 bis 1)'})
    fig_gap.update_traces(marker=dict(size=8, opacity=0.7), selector=dict(mode='markers'))
    st.plotly_chart(fig_gap, use_container_width=True)

if __name__ == "__main__":
    render_dashboard()