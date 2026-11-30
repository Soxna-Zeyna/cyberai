import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics import precision_score, recall_score

st.set_page_config(page_title="CyberAI", page_icon="🛡️", layout="wide")

@st.cache_resource
def load():
    return (joblib.load("rf.pkl"), joblib.load("iso.pkl"),
            joblib.load("scaler.pkl"), joblib.load("columns.pkl"))

rf, iso, scaler, columns = load()

def predict(df):
    drop = [c for c in ["label", "difficulty", "target"] if c in df.columns]
    X = pd.get_dummies(df.drop(columns=drop),
                       columns=["protocol_type", "service", "flag"])
    X = X.reindex(columns=columns, fill_value=0).astype(float)
    Xs = scaler.transform(X)
    out = df.copy()
    out["RF"] = rf.predict(Xs)
    out["Anomalie"] = (iso.predict(Xs) == -1).astype(int)
    out["Alerte"] = ((out["RF"] == 1) | (out["Anomalie"] == 1)).astype(int)
    out["Score"] = (-iso.score_samples(Xs)).round(3)
    return out

st.title("🛡️ CyberAI – Détection intelligente des cybermenaces")
st.caption("Random Forest (classification) + Isolation Forest (anomalies)")

file = st.file_uploader("Charger un CSV de trafic réseau (format NSL-KDD, avec en-têtes)", type="csv")
df = pd.read_csv(file) if file else pd.read_csv("demo_data.csv")
res = predict(df)

total = len(res)
alertes = int(res["Alerte"].sum())
c1, c2, c3, c4 = st.columns(4)
c1.metric("Connexions analysées", total)
c2.metric("Alertes", alertes)
c3.metric("Taux d'alerte", f"{alertes/total:.1%}")
c4.metric("Statut", "⚠️ Menaces détectées" if alertes else "✅ Sécurisé")

g1, g2 = st.columns(2)
with g1:
    st.subheader("Alertes dans le temps")
    st.line_chart(res["Alerte"].groupby(res.index // 50).sum())
with g2:
    st.subheader("Services les plus ciblés")
    st.bar_chart(res[res["Alerte"] == 1]["service"].value_counts().head(8))

st.subheader("Alertes les plus suspectes")
cols = ["protocol_type", "service", "flag", "src_bytes", "dst_bytes",
        "RF", "Anomalie", "Score"]
st.dataframe(res[res["Alerte"] == 1].sort_values("Score", ascending=False)
             .head(20)[cols], use_container_width=True)

if "target" in res:
    st.subheader("Performance sur ces données")
    p = precision_score(res["target"], res["Alerte"])
    r = recall_score(res["target"], res["Alerte"])
    st.write(f"Précision : **{p:.3f}** | Rappel : **{r:.3f}**")