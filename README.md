# 📈 Analyse et prévision de séries temporelles (ARIMA / SARIMA)

Application Streamlit permettant :
- d'importer des fichiers CSV / TXT / Excel
- de détecter automatiquement le séparateur
- de visualiser une série temporelle
- de réaliser une décomposition STL
- de tester la stationnarité (ADF)
- d'afficher ACF / PACF
- d'entraîner des modèles ARIMA ou SARIMA
- de générer des prévisions

## 🚀 Déploiement

Cette application est conçue pour être déployée gratuitement sur **Streamlit Community Cloud**.

### Étapes :
1. Mettre ce dépôt sur GitHub
2. Aller sur https://streamlit.io/cloud
3. Cliquer sur **New app**
4. Sélectionner ce repo
5. Choisir `app.py` comme fichier principal
6. Déployer

## 📦 Installation locale

```bash
pip install -r requirements.txt
streamlit run app.py
