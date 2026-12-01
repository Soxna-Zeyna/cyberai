import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics import precision_score, recall_score

st.set_page_config(page_title="CyberAI", page_icon="🛡️", layout="wide")

COLS = ["duration","protocol_type","service","flag","src_bytes","dst_bytes",
"land","wrong_fragment","urgent","hot","num_failed_logins","logged_in",
"num_compromised","root_shell","su_attempted","num_root","num_file_creations",
"num_shells","num_access_files","num_outbound_cmds","is_host_login",
"is_guest_login","count","srv_count","serror_rate","srv_serror_rate",
"rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate",
"srv_diff_host_rate","dst_host_count","dst_host_srv_count",
"dst_host_same_srv_rate","dst_host_diff_srv_rate",
"dst_host_same_src_port_rate","dst_host_srv_diff_host_rate",
"dst_host_serror_rate","dst_host_srv_serror_rate","dst_host_rerror_rate",
"dst_host_srv_rerror_rate","label","difficulty"]
FEATURES = COLS[:41]
MAX_ROWS = 20000

@st.cache_resource
def load():
    return (joblib.load("rf.pkl"), joblib.load("iso.pkl"),
            joblib.load("scaler.pkl"), joblib.load("columns.pkl"))

rf, iso, scaler, columns = load()


def read_file(file):
    """Lit un CSV avec en-têtes, ou un fichier NSL-KDD brut sans en-têtes."""
    df = pd.read_csv(file)
    if "protocol_type" in df.columns:
        return df
    file.seek(0)
    raw = pd.read_csv(file, header=None)
    if raw.shape[1] == 43:
        raw.columns = COLS
        return raw
    if raw.shape[1] == 42:
        raw.columns = COLS[:41] + ["label"]
        return raw
    return None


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


def format_error(titre):
    st.error(titre)
    st.info(
        "**Format attendu :** un fichier CSV de trafic réseau au format NSL-KDD, "
        "avec 41 colonnes descriptives (duration, protocol_type, service, flag, "
        "src_bytes, dst_bytes, ...). Une colonne `label` ou `target` est facultative "
        "et permet d'afficher la précision et le rappel.\n\n"
        "Pour tester, utilise le fichier de démonstration `demo_data.csv` "
        "disponible sur le dépôt GitHub du projet."
    )
    st.stop()


st.title("🛡️ CyberAI – Détection intelligente des cybermenaces")
st.caption("Random Forest (classification) + Isolation Forest (anomalies)")

file = st.file_uploader(
    "Charger un CSV de trafic réseau (format NSL-KDD)", type="csv")

if file is None:
    df = pd.read_csv("demo_data.csv")
    st.caption("Données affichées : échantillon de démonstration (2 000 connexions).")
else:
    try:
        df = read_file(file)
    except Exception:
        df = None
    if df is None or len(df) == 0:
        format_error("❌ Ce fichier n'a pas pu être lu : le format n'est pas celui de NSL-KDD.")
    manquantes = [c for c in FEATURES if c not in df.columns]
    if manquantes:
        format_error(f"❌ Il manque {len(manquantes)} colonne(s) obligatoire(s), "
                     f"par exemple : {', '.join(manquantes[:5])}.")
    if len(df) > MAX_ROWS:
        st.warning(f"Fichier volumineux : seules les {MAX_ROWS} premières "
                   f"connexions sont analysées.")
        df = df.head(MAX_ROWS)
    st.success(f"✅ Fichier chargé : {len(df)} connexions.")

if "label" in df.columns and "target" not in df.columns:
    df["target"] = (df["label"] != "normal").astype(int)

try:
    res = predict(df)
except Exception:
    format_error("❌ Le fichier contient des valeurs que le modèle ne peut pas lire "
                 "(texte à la place de nombres, par exemple).")

total = len(res)
alertes = int(res["Alerte"].sum())
c1, c2, c3, c4 = st.columns(4)
c1.metric("Connexions analysées", total)
c2.metric("Alertes", alertes)
c3.metric("Taux d'alerte", f"{alertes/total:.1%}")
c4.metric("Statut", "⚠️ Menaces détectées" if alertes else "✅ Sécurisé")

g1, g2 = st.columns(2)
with g1:
    st.subheader("Alertes par blocs de 50 connexions")
    st.line_chart(res["Alerte"].reset_index(drop=True)
                  .groupby(lambda i: i // 50).sum())
with g2:
    st.subheader("Services les plus ciblés")
    cibles = res[res["Alerte"] == 1]["service"].value_counts().head(8)
    if len(cibles):
        st.bar_chart(cibles)
    else:
        st.write("Aucune alerte dans ce fichier.")

st.subheader("Alertes les plus suspectes")
cols = ["protocol_type", "service", "flag", "src_bytes", "dst_bytes",
        "RF", "Anomalie", "Score"]
if alertes:
    st.dataframe(res[res["Alerte"] == 1].sort_values("Score", ascending=False)
                 .head(20)[cols], use_container_width=True)
else:
    st.write("Aucune alerte : le trafic de ce fichier semble normal.")

if "target" in res.columns and res["target"].nunique() > 0:
    st.subheader("Performance sur ces données")
    p = precision_score(res["target"], res["Alerte"], zero_division=0)
    r = recall_score(res["target"], res["Alerte"], zero_division=0)
    st.write(f"Précision : **{p:.3f}** | Rappel : **{r:.3f}**")
