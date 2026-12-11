
import streamlit as st
import pandas as pd
import plotly.express as px

# Configuration de la page
st.set_page_config(
    page_title="Iris Classification",
    layout="wide"
)

# Titre
st.title("Iris Flower Classification")

st.write("Exploration et analyse des données Iris")

# Chargement du dataset
@st.cache_data
def load_data():
    return pd.read_csv("data/dataset.csv")

df = load_data()

# Filtrage
st.sidebar.header("Filtres")

classes = st.sidebar.multiselect(
    "Choisir les classes",
    options=sorted(df["classe"].unique()),
    default=sorted(df["classe"].unique())
)

df_filtre = df[df["classe"].isin(classes)]

# Indicateurs
col1, col2, col3 = st.columns(3)

col1.metric("Observations", len(df_filtre))
col2.metric("Features", 4)
col3.metric("Classes", df_filtre["classe"].nunique())

# Tableau
st.subheader("Aperçu des données")
st.dataframe(df_filtre)

# Statistiques
st.subheader("Statistiques descriptives")
st.dataframe(df_filtre.describe())

# Graphique
st.subheader("Visualisation des données")

fig = px.scatter(
    df_filtre,
    x="sepal length (cm)",
    y="petal length (cm)",
    color="classe",
    title="Sepal Length vs Petal Length"
)

st.plotly_chart(fig, width="stretch")



# ==================================
# Entrainement du modele ML
# ==================================

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

@st.cache_resource
def train_model(data):

    # Separation des donnees
    X = data.drop(columns=["classe"])
    y = data["classe"]

    # Division: 80% entrainement, 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Creation du modele
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    # Entrainement
    model.fit(X_train, y_train)

    # Prediction sur les donnees de test
    y_pred = model.predict(X_test)

    # Evaluation
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=sorted(y.unique())
    )

    return model, accuracy, f1, cm, X.columns.tolist()


# Appel de la fonction
model, accuracy, f1, cm, features = train_model(df)

# Affichage des resultats
st.subheader("Evaluation du modele")

col1, col2 = st.columns(2)

col1.metric("Accuracy", f"{accuracy:.2%}")
col2.metric("F1-Score", f"{f1:.2%}")

st.write("Matrice de confusion")

st.dataframe(
    pd.DataFrame(
        cm,
        index=["Classe 0", "Classe 1", "Classe 2"],
        columns=["Classe 0", "Classe 1", "Classe 2"]
    )
)



# ==================================
# Interface de prediction
# ==================================

st.subheader("Prediction d'une nouvelle fleur")

st.write("Entrez les mesures de la fleur :")

valeurs = {}

for feat in features:
    vmin = float(df[feat].min())
    vmax = float(df[feat].max())
    vmoy = float(df[feat].mean())

    valeurs[feat] = st.sidebar.slider(
        feat,
        min_value=vmin,
        max_value=vmax,
        value=vmoy
    )

if st.button("Lancer la prediction"):

    X_new = pd.DataFrame([valeurs])

    prediction = model.predict(X_new)[0]

    probabilites = model.predict_proba(X_new)[0]

    noms_classes = {
        0: "Iris Setosa",
        1: "Iris Versicolor",
        2: "Iris Virginica"
    }

    st.success(
        f"Classe predite : {noms_classes[prediction]}"
    )

    st.write("Probabilites de prediction :")

    for classe, proba in zip(model.classes_, probabilites):
        st.write(
            f"{noms_classes[classe]} : {proba:.2%}"
        )
