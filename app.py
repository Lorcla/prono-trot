from datetime import datetime
import os
import re
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier
import streamlit as st

st.set_page_config(
    page_title="Prono Trot IA", page_icon="🐎", layout="centered"
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    ),
    "Accept": "application/json",
}

def encoder_deferrage(valeur):
  mapping = {
      "DEFERRE_QUATRE_PIEDS": 2,
      "DEFERRE_ANTERIEURS_POSTERIEURS": 2,
      "D4": 2,
      "DEFERRE_ANTERIEURS": 1,
      "DA": 1,
      "DEFERRE_POSTERIEURS": 1,
      "DP": 1,
  }
  return mapping.get(str(valeur).upper(), 0)

def raccourcir_deferrage(valeur):
  mapping = {
      "DEFERRE_QUATRE_PIEDS": "D4",
      "DEFERRE_ANTERIEURS_POSTERIEURS": "D4",
      "DEFERRE_ANTERIEURS": "DA",
      "DEFERRE_POSTERIEURS": "DP",
      "PROTEGE_ANTERIEURS_DEFERRRE_POSTERIEURS": "DP",
  }
  return mapping.get(str(valeur).upper(), "FER")

def analyser_musique_trot(musique_brute, nb_courses=5):
  if not isinstance(musique_brute, str) or not musique_brute.strip():
    return pd.Series([0.0, 0.0])

  musique_propre = re.sub(r"\(\d+\)", "", musique_brute)
  performances = re.findall(r"([0-9DTA])[am]", musique_propre)[:nb_courses]

  if not performances:
    return pd.Series([0.0, 0.0])

  nb_fautes = 0
  score_forme = 0
  poids_recence = [1.5, 1.3, 1.1, 0.9, 0.7]

  for i, perf in enumerate(performances):
    poids = poids_recence[i] if i < len(poids_recence) else 0.5
    if perf in ["D", "T", "A"]:
      nb_fautes += 1
      points = 0
    elif perf == "0":
      points = 1
    else:
      points = max(0, 11 - int(perf))
    score_forme += points * poids

  return pd.Series([round(score_forme, 2), round(nb_fautes / len(performances), 2)])

@st.cache_resource
def charger_et_entrainer_ia():
  dossier_script = os.path.dirname(os.path.abspath(__file__))
  fichier_csv = os.path.join(dossier_script, "base_trot_30j.csv")
  df_hist = pd.read_csv(fichier_csv, sep=";")

  stats_drivers = df_hist.groupby("driver")["dans_le_quinte"].mean().to_dict()
  df_hist["taux_driver"] = df_hist["driver"].map(stats_drivers).fillna(0.15)

  features = [
      "score_forme",
      "taux_faute",
      "deferre_num",
      "cote_direct",
      "gains",
      "taux_driver",
  ]

  ia_quinte = RandomForestClassifier(
      n_estimators=200, max_depth=6, random_state=42
  )
  ia_quinte.fit(df_hist[features], df_hist["dans_le_quinte"])

  ia_tierce = RandomForestClassifier(
      n_estimators=200, max_depth=6, random_state=42
  )
  ia_tierce.fit(df_hist[features], df_hist["dans_le_tierce"])

  return ia_quinte, ia_tierce, stats_drivers, features, len(df_hist)

def recuperer_participants(date_str, reunion, course):
  sous_domaine = "relais-pmu" + ".claudylorent" + ".workers.dev"
  mon_relais = "https://" + sous_domaine

  url = f"{mon_relais}/rest/client/61/programme/{date_str}/{reunion}/{course}/participants"
  try:
    resp = requests.get(url, headers=HEADERS, timeout=10)
    if resp.status_code == 200:
      return resp.json().get("participants", []), None
    elif resp.status_code == 404:
      return None, "Course introuvable à cette date."
    else:
      return None, f"Erreur du serveur PMU (Code {resp.status_code})."
  except Exception as e:
    return None, f"Impossible de joindre le relais : {e}"



# --- INTERFACE MOBILE ---
st.title("🐎 Prono Trot IA")

try:
  ia_quinte, ia_tierce, stats_drivers, features, nb_lignes = (
      charger_et_entrainer_ia()
  )
  st.caption(f"IA entraînée sur {nb_lignes} performances réelles")
except Exception as e:
  st.error(f"Erreur de chargement de la base CSV : {e}")
  st.stop()

col1, col2, col3 = st.columns(3)
with col1:
  date_choisie = st.date_input("Date", datetime.now())
with col2:
  reunion = st.selectbox("Réunion", [f"R{i}" for i in range(1, 10)], index=0)
with col3:
  course = st.selectbox("Course", [f"C{i}" for i in range(1, 12)], index=0)

if st.button("🚀 Calculer les pronostics", use_container_width=True, type="primary"):
  date_str = date_choisie.strftime("%d%m%Y")

  with st.spinner("Analyse des partants en cours..."):
    participants, erreur = recuperer_participants(date_str, reunion, course)
    if erreur:
      st.warning(f"{erreur} ({reunion}{course} du {date_choisie.strftime('%d/%m/%Y')})")
      st.stop()

    partants = []
    for p in participants:
      if p.get("statut") == "NON_PARTANT":
        continue
      cote = p.get("dernierRapportDirect", {}).get("rapport")
      if cote is None:
        cote = p.get("dernierRapportReference", {}).get("rapport", 50.0)

      partants.append({
          "N°": p.get("numPmu"),
          "Cheval": p.get("nom"),
          "driver": p.get("driver"),
          "musique": p.get("musique", ""),
          "deferre_brut": p.get("deferre", "FERRE"),
          "Cote": float(cote),
          "gains": p.get("gainsParticipant", {}).get("gainsCarriere", 0),
      })

    if not partants:
      st.warning("Aucun partant trouvé pour cette course.")
      st.stop()

    df_course = pd.DataFrame(partants)
    df_course[["score_forme", "taux_faute"]] = df_course["musique"].apply(
        analyser_musique_trot
    )
    df_course["deferre_num"] = df_course["deferre_brut"].apply(
        encoder_deferrage
    )
    df_course["Fer"] = df_course["deferre_brut"].apply(raccourcir_deferrage)
    df_course["taux_driver"] = df_course["driver"].map(stats_drivers).fillna(0.15)
    df_course["cote_direct"] = df_course["Cote"]

    df_course["Tiercé %"] = (
        ia_tierce.predict_proba(df_course[features])[:, 1] * 100
    ).round(1)
    df_course["Quinté %"] = (
        ia_quinte.predict_proba(df_course[features])[:, 1] * 100
    ).round(1)
    df_course["indice_value"] = df_course["Quinté %"] * df_course["Cote"]

    # Calcul des 4 scénarios
    prono_secu = df_course.sort_values(by="Quinté %", ascending=False)

    cand_val = df_course[df_course["Quinté %"] >= 15.0]
    if len(cand_val) < 5:
      cand_val = df_course
    prono_val = cand_val.sort_values(by="indice_value", ascending=False)

    df_course["score_terrain"] = (
        df_course["score_forme"]
        + (df_course["deferre_num"] * 6)
        + (df_course["taux_driver"] * 30)
        - (df_course["taux_faute"] * 25)
    )
    prono_ter = df_course.sort_values(by="score_terrain", ascending=False)

    num_fav = prono_secu.iloc[0]["N°"]
    nom_fav = prono_secu.iloc[0]["Cheval"]
    df_sans_fav = df_course[df_course["N°"] != num_fav].copy()
    df_sans_fav["score_revanche"] = (
        df_sans_fav["Quinté %"] + (1 - df_sans_fav["taux_faute"]) * 10
    )
    prono_sans_fav = df_sans_fav.sort_values(
        by="score_revanche", ascending=False
    )

    st.subheader(f"🎟️ Les 4 Tickets ({reunion}{course})")
    st.success(
        f"**1. Sécurité (IA) :** {' - '.join(prono_secu['N°'].head(5).astype(str))}"
    )
    st.info(
        f"**2. Gros Rapports :** {' - '.join(prono_val['N°'].head(5).astype(str))}"
    )
    st.warning(
        f"**3. Forme & Régularité :** {' - '.join(prono_ter['N°'].head(5).astype(str))}"
    )
    st.error(
        f"**4. Sans le Favori ({num_fav} - {nom_fav}) :** {' - '.join(prono_sans_fav['N°'].head(5).astype(str))}"
    )

    st.subheader("📊 Détail des chances")
    cols_affichage = [
        "N°",
        "Cheval",
        "Fer",
        "Cote",
        "Tiercé %",
        "Quinté %",
        "taux_faute",
    ]
    st.dataframe(
        prono_secu[cols_affichage].head(10),
        use_container_width=True,
        hide_index=True,
    )
