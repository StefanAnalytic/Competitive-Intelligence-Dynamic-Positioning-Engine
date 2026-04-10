"""
src/pricing_model.py
Trainiert ein multivariates hedonisches Preismodell sowie einen XGBoost-Regressor.
Quantifiziert den finanziellen Wert von Produkt-Features und identifiziert Marge-Leaks.
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import os

def execute_hedonic_pricing():
    """
    Analysiert den E-Commerce-Markt, berechnet Feature Importance und identifiziert 
    Preisabweichungen (Über-/Unterbepreisung) pro SKU.
    
    Interview-Tipp: Betone hier die Architektur-Entscheidung für ein Dual-Modell. 
    1. statsmodels (OLS Regression) wird genutzt, um dem Management statistische Signifikanz 
       (p-Werte, Konfidenzintervalle) für den Wert eines Features zu beweisen. 
    2. XGBoost wird genutzt, da es nicht-lineare Effekte erfasst und in Studien traditionelle 
       hedonische Regressionen in der Vorhersagegenauigkeit massiv schlägt (z.B. 84% vs 42%). 
       Es liefert den 'Gain' Metrik für Feature Importance.
    Die Kombination schützt die Marge durch präzise Detektion von Unterbepreisungen.
    """
    print("Lade Marktdaten für die hedonische Modellierung...")
    df = pd.read_csv('data/raw_market_data.csv')
    
    # Relevante kontinuierliche Variablen für die Wertschöpfung
    features = ['ram_gb', 'storage_gb', 'battery_mah']
    X = df[features]
    y = df['final_price']
    
    # Standardisierung für numerische Stabilität
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=features)
    
    # -------------------------------------------------------------------------
    # 1. Statsmodels OLS (Theoretisches Hedonisches Modell)
    # -------------------------------------------------------------------------
    # Hinzufügen einer Konstanten (Intercept / beta_0)
    X_ols = sm.add_constant(X)
    ols_model = sm.OLS(y, X_ols.astype(float)).fit()
    
    print("\n--- Hedonische OLS Regression (statsmodels) ---")
    print(ols_model.summary().tables) # Ausgabe der Koeffizienten, Standardfehler und p-Werte
    
    # -------------------------------------------------------------------------
    # 2. eXtreme Gradient Boosting (XGBoost Regressor)
    # -------------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    # Konfiguration des Gradient Boosting Ensembles
    xgb = XGBRegressor(n_estimators=150, learning_rate=0.05, max_depth=6, random_state=42)
    xgb.fit(X_train, y_train)
    
    preds = xgb.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    
    print("\n--- XGBoost Prädiktive Performance ---")
    print(f"Root Mean Squared Error (RMSE): ${rmse:.2f}")
    print(f"R-squared: {r2:.4f}")
    
    # Extraktion der Feature Importance basierend auf dem 'Gain'
    importance_scores = xgb.feature_importances_
    feat_imp_df = pd.DataFrame({
        'Feature': features,
        'Importance_Gain': importance_scores
    }).sort_values(by='Importance_Gain', ascending=False)
    
    print("\n--- XGBoost Feature Importance (Gain) ---")
    print(feat_imp_df.to_string(index=False))
    
    # -------------------------------------------------------------------------
    # 3. Ableitung strategischer Business-Entscheidungen (Mispricing)
    # -------------------------------------------------------------------------
    # Wir nutzen das akkuratere XGBoost-Modell, um den wahren "intrinsischen" Wert zu berechnen
    df['predicted_intrinsic_value'] = xgb.predict(X_scaled)
    df['pricing_delta'] = df['final_price'] - df['predicted_intrinsic_value']
    
    # Segmentierung der Marktpositionierung basierend auf einem 10% Toleranzband
    conditions = [
        (df['pricing_delta'] > df['predicted_intrinsic_value'] * 0.10),
        (df['pricing_delta'] < -df['predicted_intrinsic_value'] * 0.10)
    ]
    choices = ['Overpriced', 'Underpriced']
    df['market_position'] = np.select(conditions, choices, default='Optimally Priced')
    
    # Export der Resultate
    df.to_csv('data/pricing_insights.csv', index=False)
    feat_imp_df.to_csv('data/feature_importance.csv', index=False)
    print("\nPreismodellierung abgeschlossen. Insights gespeichert unter data/pricing_insights.csv")

if __name__ == "__main__":
    execute_hedonic_pricing()