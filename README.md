# 🎯 Competitive Intelligence & Dynamic Positioning Engine

## Executive Summary
Dieses Repository beinhaltet eine end-to-end Machine Learning Architektur für E-Commerce-Plattformen. Inspiriert von Dynamic Positioning (DP) Systemen aus der Offshore-Technik, filtert die Engine das "Rauschen" aus unstrukturierten Marktdaten, verfolgt die Manöver der Wettbewerber automatisiert und liefert präzise Steuerungsimpulse für das Pricing und die Portfolio-Erweiterung.

## 📈 Geschäftlicher Mehrwert (Business Value)

* **Margin Protection & Hedonic Pricing:** Durch den Einsatz multivariater OLS-Modelle (statsmodels) beweisen wir die statistische Signifikanz von Feature-Werten (RAM, Speicherkapazität). Die simultane Anwendung eines XGBoost-Regressors maximiert die Vorhersagegenauigkeit (bis zu 84% gegenüber traditionellen 42%), erfasst nicht-lineare Marktdynamiken und identifiziert "Margin Leaks" (unterbepreiste Produkte), die sofortige Preiskorrekturen erfordern.
* **Skalierbares Competitor Tracking (Record Linkage):** Anstatt Kataloge manuell zu mappen, löst die Engine das Record Linkage Problem vollautomatisch. Die Synthese aus dichtebasierten Vektor-Einbettungen (SentenceTransformers zur Synonym-Erkennung) und der Levenshtein-Distanz (für fehlerresistentes Text-Matching) eliminiert den administrativen Overhead der Wettbewerbsbeobachtung.
* **Data-Driven Innovation (Market Gaps):** Die Architektur nutzt TextBlob für unüberwachtes Opinion Mining auf Kundenrezensionen und kombiniert dies mit dichtebasiertem DBSCAN-Clustering. DBSCAN klassifiziert strukturelle Outlier explizit als Rauschen (-1). Diese unbesetzten, aber hoch bewerteten Zonen sind "Sweet Spots" – klare Signale für erfolgreiche neue Produkt-Launches in schwach kompetitiven Nischen.

## 🛠 Technische Spezifikationen & Stack
* **Datensimulation:** `Faker` (Umgeht Scraper-Blockaden und IP-Sperren während der R&D Phase)
* **Natural Language Processing:** `spaCy` (Linguistisches Pre-Processing), `SentenceTransformers` (Semantic Search), `fuzzywuzzy` (Lexical Edit Distance)
* **Ökonometrie & Regression:** `XGBoost` (Gradient Boosting Ensembles), `statsmodels` (Linear OLS)
* **Clustering:** `scikit-learn` (DBSCAN)
* **Visualisierung:** `Streamlit`, `Plotly`

## 🚀 Lokale Bereitstellung

Stellen Sie sicher, dass die Python-Umgebung aktiviert und die `requirements.txt` installiert ist. Führen Sie die Pipeline sequenziell aus:

```bash
# 1. Daten generieren
python src/data_collection.py

# 2. Portfolio mit Konkurrenz mappen
python src/matching.py

# 3. Features monetär bewerten & Marge prüfen
python src/pricing_model.py

# 4. Marktlücken mittels Sentiment-Clustern finden
python src/market_gap.py


## Um das vollständige System nach Ausführung der Datenpipeline in der interaktiven Ansicht zu laden, führen Sie folgenden Befehl im Hauptverzeichnis aus:
Bash
streamlit run app/dashboard.py