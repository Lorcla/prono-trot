import base64
from datetime import datetime
import io
import os
import re
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier
import streamlit as st

st.set_page_config(page_title="Prono Trot IA", page_icon="🐎", layout="centered")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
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

    features = ["score_forme", "taux_faute", "deferre_num", "cote_direct", "gains", "taux_driver"]

    ia_quinte = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
    ia_quinte.fit(df_hist[features], df_hist["dans_le_quinte"])

    ia_tierce = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
    ia_tierce.fit(df_hist[features], df_hist["dans_le_tierce"])

    return ia_quinte, ia_tierce, stats_drivers, features, len(df_hist)

def obtenir_url_relais():
    sous_domaine = "relais-pmu" + ".claudylorent" + ".workers.dev"
    return "https://" + sous_domaine

def recuperer_participants(date_str, reunion, course):
    mon_relais = obtenir_url_relais()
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

def recuperer_arrivee_officielle(date_str, reunion, course):
    mon_relais = obtenir_url_relais()
    url = f"{mon_relais}/rest/client/61/programme/{date_str}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        if resp.status_code != 200:
            return []
        reunions = resp.json().get("programme", {}).get("reunions", [])
        num_r = int(reunion.replace("R", ""))
        num_c = int(course.replace("C", ""))
        for r in reunions:
            if r.get("numOfficiel") == num_r:
                for c in r.get("courses", []):
                    if c.get("numOrdre") == num_c:
                        ordre = c.get("ordreArrivee", [])
                        return [num for sous_liste in ordre for num in sous_liste]
    except Exception:
        pass
    return []

def sauvegarder_sur_github(df_nouvelles_lignes):
    if "GITHUB_TOKEN" not in st.secrets:
        return False, "Clé GITHUB_TOKEN manquante dans les Secrets Streamlit."

    token = st.secrets["GITHUB_TOKEN"]
    domaine_gh = "api" + ".github.com"
    url_api = f"https://{domaine_gh}/repos/Lorcla/prono-trot/contents/base_trot_30j.csv"

    headers_gh = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github.v3+json",
    }

    resp = requests.get(url_api, headers=headers_gh, timeout=15)
    if resp.status_code != 200:
        return False, f"Erreur lecture GitHub ({resp.status_code})"

    data_gh = resp.json()
    sha_actuel = data_gh["sha"]

    download_url = data_gh["download_url"]
    csv_texte = requests.get(download_url, timeout=15).text
    df_ancien = pd.read_csv(io.StringIO(csv_texte), sep=";")

    colonnes_communes = [c for c in df_ancien.columns if c in df_nouvelles_lignes.columns]
    df_ajout = df_nouvelles_lignes[colonnes_communes].copy()

    for col in df_ancien.columns:
        if col not in df_ajout.columns:
            df_ajout[col] = ""

    df_ajout = df_ajout[df_ancien.columns]
    df_total = pd.concat([df_ancien, df_ajout], ignore_index=True)
    df_total.drop_duplicates(keep="last", inplace=True)

    nouveau_csv = df_total.to_csv(index=False, sep=";")
    contenu_encode = base64.b64encode(nouveau_csv.encode("utf-8")).decode("utf-8")

    payload = {
        "message": "Apprentissage IA : ajout nouvelle course depuis GSM",
        "content": contenu_encode,
        "sha": sha_actuel,
    }
    put_resp = requests.put(url_api, json=payload, headers=headers_gh, timeout=20)
    if put_resp.status_code == 200 or put_resp.status_code == 201:
        return True, f"Mémoire mise à jour ({len(df_total)} lignes au total) !"
    return False, f"Erreur envoi GitHub ({put_resp.status_code})"

def evaluer_ticket(liste_numeros, arrivee):
    top5_reel = set(arrivee[:5])
    top3_reel = set(arrivee[:3])
    trouves_quinte = [n for n in liste_numeros if n in top5_reel]
    trouves_tierce = [n for n in liste_numeros[:3] if n in top3_reel]

    nb_q = len(trouves_quinte)
    detail = f"**{nb_q}/5** dans le Quinté"
    if trouves_quinte:
        detail += f" (N° {', '.join(map(str, trouves_quinte))})"
    if len(trouves_tierce) == 3:
        detail += " 🏆 **TIERCÉ TROUVÉ !**"
    elif nb_q == 5:
        detail += " 🎉 **QUINTÉ TROUVÉ !**"
    return detail

st.title("🐎 Prono Trot IA")

try:
    ia_quinte, ia_tierce, stats_drivers, features, nb_lignes = charger_et_entrainer_ia()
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

if st.button("🚀 Calculer & Vérifier", use_container_width=True, type="primary"):
    date_str = date_choisie.strftime("%d%m%Y")

    with st.spinner("Analyse des partants et vérification des résultats..."):
        participants, erreur = recuperer_participants(date_str, reunion, course)
        if erreur:
            st.warning(f"{erreur} ({reunion}{course} du {date_choisie.strftime('%d/%m/%Y')})")
            st.stop()

        partants = []
        for p in participants:
            if p.get("statut") == "NON_PARTANT":
                continue
            cote = (
                p.get("dernierRapportDirect", {}).get("rapport")
                or p.get("dernierRapportReference", {}).get("rapport")
                or p.get("rapportDirect", {}).get("rapport")
                or p.get("rapportReference", {}).get("rapport")
                or p.get("coteProbable")
                or 50.0
            )


            partants.append({
                "date": date_str,
                "reunion": reunion,
                "course": course,
                "numero": p.get("numPmu"),
                "N°": p.get("numPmu"),
                "cheval": p.get("nom"),
                "Cheval": p.get("nom"),
                "driver": p.get("driver"),
                "musique": p.get("musique", ""),
                "deferre": p.get("deferre", "FERRE"),
                "deferre_brut": p.get("deferre", "FERRE"),
                "cote_direct": float(cote),
                "Cote": float(cote),
                "gains": p.get("gainsParticipant", {}).get("gainsCarriere", 0),
            })

        if not partants:
            st.warning("Aucun partant trouvé pour cette course.")
            st.stop()

        df_course = pd.DataFrame(partants)
        df_course[["score_forme", "taux_faute"]] = df_course["musique"].apply(analyser_musique_trot)
        df_course["deferre_num"] = df_course["deferre_brut"].apply(encoder_deferrage)
        df_course["Fer"] = df_course["deferre_brut"].apply(raccourcir_deferrage)
        df_course["taux_driver"] = df_course["driver"].map(stats_drivers).fillna(0.15)

        proba_tierce_ia = ia_tierce.predict_proba(df_course[features])[:, 1] * 100
        proba_quinte_ia = ia_quinte.predict_proba(df_course[features])[:, 1] * 100
        proba_cote = (100 / df_course["Cote"].clip(lower=1.1)).clip(upper=85.0)

        df_course["Tiercé %"] = (
            (proba_tierce_ia * 0.75) + (proba_cote * 0.25) - (df_course["taux_faute"] * 10)
        ).clip(lower=1.0, upper=95.0).round(1)

        df_course["Quinté %"] = (
            (proba_quinte_ia * 0.75) + (proba_cote * 0.25) - (df_course["taux_faute"] * 10)
        ).clip(lower=1.0, upper=95.0).round(1)

        df_course["indice_value"] = df_course["Quinté %"] * df_course["Cote"]

        prono_secu = df_course.sort_values(by="Tiercé %", ascending=False)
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

        t1 = prono_secu["N°"].head(5).tolist()
        t2 = prono_val["N°"].head(5).tolist()
        t3 = prono_ter["N°"].head(5).tolist()
        t4 = prono_sans_fav["N°"].head(5).tolist()

        st.session_state["derniere_course"] = {
            "reunion": reunion,
            "course": course,
            "date_str": date_str,
            "df_course": df_course,
            "t1": t1,
            "t2": t2,
            "t3": t3,
            "t4": t4,
            "num_fav": num_fav,
            "nom_fav": nom_fav,
        }

if "derniere_course" in st.session_state:
    data = st.session_state["derniere_course"]
    df_course = data["df_course"]
    t1, t2, t3, t4 = data["t1"], data["t2"], data["t3"], data["t4"]

    st.subheader(f"🎟️ Les 4 Tickets ({data['reunion']}{data['course']})")
    st.success(f"**1. Sécurité (IA) :** {' - '.join(map(str, t1))}")
    st.info(f"**2. Gros Rapports :** {' - '.join(map(str, t2))}")
    st.warning(f"**3. Forme & Régularité :** {' - '.join(map(str, t3))}")
    st.error(
        f"**4. Sans le Favori ({data['num_fav']} - {data['nom_fav']}) :** {' - '.join(map(str, t4))}"
    )

    arrivee = recuperer_arrivee_officielle(
        data["date_str"], data["reunion"], data["course"]
    )
    if arrivee:
        st.subheader("🏁 Comparaison avec l'Arrivée Réelle")
        st.markdown(
            f"**Arrivée officielle (Top 5) :** `{' - '.join(map(str, arrivee[:5]))}`"
        )
        st.write(f"- **Ticket 1 (Sécurité) :** {evaluer_ticket(t1, arrivee)}")
        st.write(f"- **Ticket 2 (Gros Rapports) :** {evaluer_ticket(t2, arrivee)}")
        st.write(f"- **Ticket 3 (Forme) :** {evaluer_ticket(t3, arrivee)}")
        st.write(f"- **Ticket 4 (Sans Favori) :** {evaluer_ticket(t4, arrivee)}")

        df_course["place_arrivee"] = df_course["N°"].apply(
            lambda x: arrivee.index(x) + 1 if x in arrivee else 99
        )
        df_course["dans_le_tierce"] = (df_course["place_arrivee"] <= 3).astype(int)
        df_course["dans_le_quinte"] = (df_course["place_arrivee"] <= 5).astype(int)

        if st.button(
            "🧠 Enregistrer ce résultat pour entraîner l'IA",
            use_container_width=True,
        ):
            with st.spinner("Envoi du résultat dans la mémoire de l'IA..."):
                succes, msg = sauvegarder_sur_github(df_course)
                if succes:
                    st.success(msg)
                    st.cache_resource.clear()
                else:
                    st.error(msg)

        df_course["Arrivée"] = df_course["N°"].apply(
            lambda x: f"{arrivee.index(x) + 1}e" if x in arrivee else "-"
        )
        prono_secu = df_course.sort_values(by="Quinté %", ascending=False)
        cols_affichage = ["Arrivée", "N°", "Cheval", "Fer", "Cote", "Quinté %"]
    else:
        st.caption(
            "⏳ Arrivée officielle pas encore disponible (revenez après la course pour comparer et entraîner l'IA)."
        )
        prono_secu = df_course.sort_values(by="Quinté %", ascending=False)
        cols_affichage = [
            "N°",
            "Cheval",
            "Fer",
            "Cote",
            "Tiercé %",
            "Quinté %",
            "taux_faute",
        ]

    st.subheader("📊 Détail des chances")
    st.dataframe(
        prono_secu[cols_affichage].head(25),
        use_container_width=True,
        hide_index=True,
    )
