# 🛡️ CyberAI – Détection intelligente des cybermenaces

Système de machine learning qui distingue le trafic réseau normal du trafic suspect.

🔗 **Démo en ligne** : https://cyberai-seynabou.streamlit.app

## Approche
- **Données** : NSL-KDD (≈126 000 connexions d'entraînement, 22 500 de test)
- **Classification** : Random Forest (normal vs attaque)
- **Détection d'anomalies** : Isolation Forest, entraîné uniquement sur du trafic normal
- **Modèle hybride** : alerte si l'un des deux modèles signale une menace

## Résultats (jeu de test)
| Modèle | Précision | Rappel | F1 |
|---|---|---|---|
| Random Forest | 0,967 | 0,607 | 0,746 |
| Isolation Forest | 0,927 | 0,703 | 0,800 |
| Hybride | 0,927 | 0,758 | 0,834 |

## Limites
Le test contient des attaques absentes de l'entraînement. Certaines (mailbomb,
snmpguess, guess_passwd) ressemblent à du trafic normal et restent difficiles à détecter.

## Technologies
Python, pandas, scikit-learn, Streamlit
