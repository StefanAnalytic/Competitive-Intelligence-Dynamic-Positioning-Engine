<div align="center">

# 🎯 Competitive Intelligence & Dynamic Positioning Engine

[![Python](https://img.shields.io/badge/Language-Python_3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/ML-XGBoost-blue?style=for-the-badge)](https://xgboost.readthedocs.io/)
[![NLP](https://img.shields.io/badge/NLP-SentenceTransformers-FF9D00?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Focus](https://img.shields.io/badge/Focus-Dynamic_Pricing-emerald?style=for-the-badge)](#)

**Eine End-to-End Machine Learning Architektur für E-Commerce-Plattformen zur automatisierten Marktüberwachung und Preisoptimierung.**

*Inspiriert von Dynamic Positioning (DP) Systemen der Offshore-Technik: Filtert das Rauschen aus unstrukturierten Marktdaten, verfolgt Wettbewerber und liefert präzise Steuerungsimpulse für das Pricing und die Portfolio-Erweiterung.*

---
</div>

## 💼 Business Value & Executive Summary

Das System eliminiert manuelle Wettbewerbsbeobachtung und übersetzt rohe Marktdaten in direkte strategische Wettbewerbsvorteile:

<table>
  <tr>
    <td><strong>💰 Margin Protection & Hedonic Pricing</strong></td>
    <td>Einsatz multivariater OLS-Modelle zur Validierung der statistischen Signifikanz von Produkt-Features (z. B. RAM, Speicher). Die simultane Anwendung eines <strong>XGBoost-Regressors</strong> maximiert die Vorhersagegenauigkeit (bis zu 84% vs. 42% traditionell), erfasst nicht-lineare Marktdynamiken und deckt <em>"Margin Leaks"</em> (unterbepreiste Produkte) für sofortige Preiskorrekturen auf.</td>
  </tr>
  <tr>
    <td><strong>🔗 Skalierbares Competitor Tracking</strong></td>
    <td>Löst das Record Linkage Problem vollautomatisch. Die Synthese aus dichtebasierten Vektor-Einbettungen (<strong>SentenceTransformers</strong> zur Synonym-Erkennung) und Levenshtein-Distanz (fehlertolerantes Text-Matching) eliminiert den administrativen Overhead beim Katalog-Mapping.</td>
  </tr>
  <tr>
    <td><strong>🎯 Data-Driven Innovation (Market Gaps)</strong></td>
    <td>Kombiniert unüberwachtes Opinion Mining auf Kundenrezensionen mit <strong>DBSCAN-Clustering</strong>. Isoliert strukturelle Outlier (Rauschen = -1) explizit als unbesetzte, aber hoch bewertete "Sweet Spots" – klare datengetriebene Signale für neue Produkt-Launches in schwach kompetitiven Nischen.</td>
  </tr>
</table>

---

## 🏗️ Technische Spezifikationen & Architektur

Die Pipeline nutzt Best-in-Class Libraries für höchste Präzision und Ausfallsicherheit:

| Technologie-Domäne | Eingesetzte Tools & Bibliotheken |
| :--- | :--- |
| 🧪 **Datensimulation** | `Faker` (Umgeht Scraper-Blockaden und IP-Sperren während der R&D Phase zur Erzeugung valider synthetischer Daten). |
| 🧠 **Natural Language Processing** | `spaCy` (Linguistisches Pre-Processing), `SentenceTransformers` (Semantic Search), `fuzzywuzzy` (Lexical Edit Distance). |
| 📈 **Ökonometrie & Regression** | `XGBoost` (Gradient Boosting Ensembles), `statsmodels` (Linear OLS). |
| 🎯 **Clustering & Segmentierung** | `scikit-learn` (DBSCAN). |
| 📊 **Visualisierung & Frontend** | `Streamlit`, `Plotly`. |

---

## 🚀 Quick Start (Lokale Bereitstellung)

<details>
<summary><b>🛠️ Installation & Ausführung (Hier klicken zum Aufklappen)</b></summary>

Stelle sicher, dass deine Python-Umgebung aktiviert und die `requirements.txt` installiert ist. 

### 1. Datenpipeline sequenziell ausführen
Die Logik ist modular getrennt. Führe diese Skripte nacheinander aus, um die Daten zu simulieren, zu matchen und die Modelle zu trainieren:

```bash
# 1. Daten generieren
python src/data_collection.py

# 2. Portfolio mit Konkurrenz mappen
python src/matching.py

# 3. Features monetär bewerten & Marge prüfen
python src/pricing_model.py

# 4. Marktlücken mittels Sentiment-Clustern finden
python src/market_gap.py
