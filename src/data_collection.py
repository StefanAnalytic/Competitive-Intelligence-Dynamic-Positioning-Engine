"""
src/data_collection.py
Simuliert einen komplexen, heterogenen E-Commerce-Markt für Unterhaltungselektronik 
zur ungestörten Validierung von Pricing- und NLP-Algorithmen.
"""

import pandas as pd
import numpy as np
from faker import Faker
import os

def generate_market_data(num_records: int = 1500) -> pd.DataFrame:
    """
    Generiert synthetische E-Commerce-Daten, die strukturelle und textuelle Variationen 
    zwischen verschiedenen Wettbewerbern aufweisen.
    
    Interview-Tipp: Erkläre hier, dass Web-Scraping durch Anti-Bot-Maßnahmen und Layout-Änderungen 
    sehr fragil ist. Die Nutzung von Faker zur Erzeugung von strukturierten, statistisch verteilten 
    synthetischen Daten ermöglicht die agile Entwicklung komplexer Machine-Learning-Architekturen, 
    ohne von der Netzwerk-Infrastruktur oder API-Limits abhängig zu sein.
    """
    fake = Faker('en_US')
    Faker.seed(42)
    np.random.seed(42)

    companies = ['OurCompany', 'PremiumTech_Gamma', 'BudgetBrand_Beta', 'StandardTech_Delta']
    categories = ['Smartphone', 'Laptop', 'Tablet', 'Smartwatch']
    
    data = []
    
    print(f"Starte Simulation von {num_records} Markt-Datensätzen...")
    for _ in range(num_records):
        company = np.random.choice(companies, p=[0.25, 0.35, 0.25, 0.15])
        category = np.random.choice(categories)
        
        # Simulation unstrukturierter Namenskonventionen zur Erschwerung des Matchings
        brand_prefix = fake.word().capitalize()
        model_suffix = str(fake.random_int(min=1, max=99)) + np.random.choice(['X', ' Pro', ' Lite', ' Max', '', ' Ultra'])
        
        if company == 'OurCompany':
            product_name = f"{category} {brand_prefix} {model_suffix}"
        else:
            # Konkurrenten nutzen abweichende Wortstellung und Synonyme
            product_name = f"{brand_prefix} {model_suffix} {category}"
        
        # Technologische Features
        ram = np.random.choice([4, 8, 16, 32, 64])
        storage = np.random.choice([128, 256, 512, 1024])
        battery = np.random.choice([3000, 4000, 4500, 5000])
        
        # Hedonische Basispreisberechnung (Preis als Funktion der Features)
        base_price = 150 + (ram * 12.5) + (storage * 0.4) + (battery * 0.03)
        
        # Unternehmensspezifische Preisstrategien
        if company == 'PremiumTech_Gamma':
            base_price *= 1.45 # Premium-Markup
        elif company == 'BudgetBrand_Beta':
            base_price *= 0.75 # Discount-Strategie
            
        # Marktrauschen und Promotions
        actual_price = base_price * np.random.uniform(0.85, 1.15)
        discount = np.random.choice([0, 0, 0, 0.05, 0.1, 0.2, 0.25])
        final_price = actual_price * (1 - discount)
        
        # Simulation textueller Rezensionen für spätere Sentiment-Analyse
        adjectives_pos = ['amazing', 'excellent', 'fast', 'reliable', 'superb', 'great value']
        adjectives_neg = ['terrible', 'overpriced', 'buggy', 'slow', 'disappointing', 'poor quality']
        
        # Bias der Rezensionen basierend auf Unternehmensstrategie
        if company == 'PremiumTech_Gamma' or company == 'OurCompany':
            probs = np.array([0.14]*6 + [0.027]*6)
            probs /= probs.sum()
            chosen_adj = np.random.choice(adjectives_pos + adjectives_neg, p=probs)
            rating_mean = 4.2
        else:
            chosen_adj = np.random.choice(adjectives_pos + adjectives_neg)
            rating_mean = 3.4
            
        review_text = f"The {product_name} is {chosen_adj}. " + fake.sentence()
        rating = max(1, min(5, int(np.random.normal(rating_mean, 0.8))))
        
        data.append({
            'product_id': fake.uuid4(),
            'company': company,
            'category': category,
            'product_name': product_name,
            'ram_gb': ram,
            'storage_gb': storage,
            'battery_mah': battery,
            'listed_price': round(actual_price, 2),
            'discount_rate': discount,
            'final_price': round(final_price, 2),
            'review_text': review_text,
            'rating': rating
        })
        
    df = pd.DataFrame(data)
    
    os.makedirs('data', exist_ok=True)
    file_path = 'data/raw_market_data.csv'
    df.to_csv(file_path, index=False)
    print(f"Simulation abgeschlossen. Daten gespeichert unter: {file_path}")
    return df

if __name__ == "__main__":
    generate_market_data()