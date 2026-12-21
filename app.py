import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Configuration moderne de la page
st.set_page_config(
    page_title="Estimation Immobilière Californie",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Style CSS personnalisé pour embellir l'interface
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        background-color: #2E7D32 !important;
        color: white !important;
        font-size: 18px !important;
        font-weight: bold !important;
        border-radius: 8px !important;
        width: 100% !important;
        padding: 10px !important;
        border: none !important;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #1B5E20 !important;
        transform: scale(1.02);
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        border-left: 6px solid #2E7D32;
        text-align: center;
    }
    .metric-val {
        font-size: 28px;
        font-weight: bold;
        color: #2E7D32;
    }
    .metric-title {
        font-size: 14px;
        color: #6c757d;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    </style>
""", unsafe_allow_html=True)

# Chargement des artefacts
@st.cache_resource
def load_artifacts():
    model = joblib.load("best_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_artifacts()

# Dictionnaire des exemples réels de test (Scénarios)
scenarios = {
    "Saisie Manuelle Customisée": None,
    "💎 San Francisco (Quartier Riche / Luxe)": {
        "med_inc": 8.3,
        "house_age": 25,
        "ave_rooms": 6.8,
        "ave_bedrms": 1.0,
        "population": 850,
        "ave_occup": 2.3,
        "latitude": 37.77,
        "longitude": -122.41
    },
    "🌴 Los Angeles (Quartier Standard Moyen)": {
        "med_inc": 4.2,
        "house_age": 35,
        "ave_rooms": 5.1,
        "ave_bedrms": 1.1,
        "population": 1500,
        "ave_occup": 3.1,
        "latitude": 34.05,
        "longitude": -118.24
    },
    "🌾 Fresno / Central Valley (Quartier Abordable / Rural)": {
        "med_inc": 2.1,
        "house_age": 15,
        "ave_rooms": 4.5,
        "ave_bedrms": 1.2,
        "population": 2100,
        "ave_occup": 3.6,
        "latitude": 36.73,
        "longitude": -119.78
    }
}

# Barre latérale (Sidebar)
with st.sidebar:
    st.markdown("## 🏠 Projet Californie")
    st.write("Ce simulateur utilise un modèle d'apprentissage automatique optimisé pour estimer le prix des logements.")
    
    st.divider()
    st.markdown("### ⚡ Chargement Rapide (Exemples Réels)")
    selected_scenario = st.selectbox(
        "Choisissez un quartier typique :",
        options=list(scenarios.keys()),
        index=0
    )
    
    st.divider()
    st.info("💡 **Note :** Les prédictions sont basées sur le dataset *California Housing*.")

# Remplissage par défaut ou automatique selon le scénario
defaults = scenarios[selected_scenario]

# Corps principal de l'application
st.title("🏠 Estimez le Prix d'un Logement en Californie")
st.write("Remplissez les détails ou choisissez un exemple concret dans la barre latérale gauche pour tester instantanément.")
st.divider()

# Organisation des saisies en colonnes
col1, col2, col3 = st.columns([1, 1, 1])

with col1:
    st.subheader("💰 Profil Socio-économique")
    med_inc = st.number_input(
        "Revenu médian (en dizaines de k$)",
        min_value=0.5,
        max_value=15.0,
        value=defaults["med_inc"] if defaults else 3.5,
        step=0.1,
        help="Revenu médian des foyers du quartier"
    )
    population = st.number_input(
        "Population totale du quartier",
        min_value=10,
        max_value=15000,
        value=defaults["population"] if defaults else 1200,
        step=50
    )

with col2:
    st.subheader("🏢 Caractéristiques Physiques")
    house_age = st.slider(
        "Âge moyen des bâtiments (ans)",
        min_value=1,
        max_value=52,
        value=defaults["house_age"] if defaults else 25
    )
    ave_rooms = st.number_input(
        "Nombre moyen de pièces / foyer",
        min_value=1.0,
        max_value=15.0,
        value=defaults["ave_rooms"] if defaults else 5.0,
        step=0.1
    )
    ave_bedrms = st.number_input(
        "Nombre moyen de chambres / foyer",
        min_value=0.5,
        max_value=5.0,
        value=defaults["ave_bedrms"] if defaults else 1.1,
        step=0.1
    )

with col3:
    st.subheader("📍 Localisation")
    latitude = st.number_input(
        "Latitude",
        min_value=32.5,
        max_value=42.0,
        value=defaults["latitude"] if defaults else 34.05,
        step=0.01
    )
    longitude = st.number_input(
        "Longitude",
        min_value=-124.5,
        max_value=-114.0,
        value=defaults["longitude"] if defaults else -118.25,
        step=0.01
    )
    ave_occup = st.number_input(
        "Membres moyens par foyer",
        min_value=1.0,
        max_value=10.0,
        value=defaults["ave_occup"] if defaults else 3.0,
        step=0.1
    )

st.divider()

# Bouton de prédiction et affichage du résultat
if st.button("🎯 Calculer l'Estimation"):
    input_df = pd.DataFrame([{
        "MedInc": med_inc,
        "HouseAge": house_age,
        "AveRooms": ave_rooms,
        "AveBedrms": ave_bedrms,
        "Population": population,
        "AveOccup": ave_occup,
        "Latitude": latitude,
        "Longitude": longitude
    }])

    # Preprocessing & Prediction
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]
    prix_dollars = max(0, prediction) * 100000

    # Affichage stylisé
    st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Prix Médian Estimé du Logement</div>
            <div class="metric-val">{prix_dollars:,.0f} $</div>
        </div>
    """, unsafe_allow_html=True)
