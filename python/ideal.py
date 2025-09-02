import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import fsolve
from scipy.interpolate import interp1d

# ==============================================================================
# --- CONFIGURATION ET DONNÉES DU PANNEAU ---
# ==============================================================================

# --- PARAMÈTRES DU PANNEAU ---
# Ns: Nombre de cellules en série. Non spécifié sur la fiche.
# 60 est une valeur standard pour un panneau avec Voc ≈ 30V. C'est un paramètre critique.
Ns = 60
# Température de base pour vos mesures (à ajuster si vous l'avez mesurée)
T_celsius_exp = 22.4

# --- DONNÉES DE LA FICHE TECHNIQUE (DATASHEET) ---
# Ces valeurs proviennent de l'i<mage que vous avez fournie.
pmax_ds = 200.0   # W
vmp_ds  = 24.6    # V
imp_ds  = 8.13    # A
voc_ds  = 30.0    # V
isc_ds  = 8.56    # A
T_celsius_ds = 25.0 # Température des conditions standards (STC)

# --- COEFFICIENTS DE TEMPÉRATURE (pour les simulations) ---
# Non spécifiés, ce sont des valeurs typiques pour un panneau poly/monocristallin.
# alpha_Isc est en % du courant Isc par degré Celsius
alpha_Isc_percent = 0.05 / 100  # 0.05% par °C
# beta_Voc est en % de la tension Voc par degré Celsius
beta_Voc_percent = -0.30 / 100 # -0.30% par °C

# --- CONFIGURATION DU SCRIPT ---
logs_directory = "logs-curve"
output_directory = "resultats_graphiques"
os.makedirs(output_directory, exist_ok=True)
k = 1.380649e-23
q = 1.60217663e-19

# ==============================================================================
# --- FONCTIONS D'ANALYSE (Très améliorées) ---
# ==============================================================================

def parse_nom_fichier(filename):
    name_upper = filename.upper()
    if '-S.LOG' in name_upper: return "Série"
    if '-P.LOG' in name_upper: return "Parallèle"
    return "Inconnu"

def extraire_points_caracteristiques(dataframe):
    if dataframe.empty: return 0, 0, 0, 0, 0
    mpp_row = dataframe.loc[dataframe['Puissance (W)'].idxmax()]
    Vmp_exp, Imp_exp, Pmax_exp = mpp_row['Tension (V)'], mpp_row['Courant (A)'], mpp_row['Puissance (W)']
    Voc_exp = dataframe.loc[dataframe['Courant (A)'].abs().idxmin()]['Tension (V)']
    Isc_exp = dataframe.loc[dataframe['Tension (V)'].abs().idxmin()]['Courant (A)']
    return Isc_exp, Voc_exp, Imp_exp, Vmp_exp, Pmax_exp

def resoudre_modele_diode(Isc, Voc, Imp, Vmp, Pmax_exp, Ns, T_celsius):
    """
    VERSION AMÉLIORÉE ET ROBUSTE : Itère sur 'a' ET 'Rs' pour trouver le meilleur
    jeu de 5 paramètres, avec des protections contre les erreurs numériques.
    """
    # Si les données d'entrée sont invalides, on arrête tout de suite.
    if Pmax_exp <= 0 or Isc <= 0 or Voc <= 0:
        return (0, 0, 0, 0, 0, 0)

    T_kelvin = T_celsius + 273.15
    Vt = Ns * k * T_kelvin / q
    
    # On définit les plages de recherche pour les paramètres inconnus
    a_candidats = np.linspace(1.0, 1.8, 15)  # Recherche sur 15 valeurs possibles pour 'a'
    Rs_candidats = np.linspace(0, Voc / Isc, 150) # Recherche sur 150 valeurs pour 'Rs'

    meilleur_resultat_global = {
        "erreur_min": np.inf,
        "meilleur_a": None,
        "meilleur_Rs": None
    }

    #print("Début de la recherche robuste du meilleur couple (a, Rs)...") # Ligne de débogage
    # Boucle sur toutes les valeurs possibles de 'a'
    for a_test in a_candidats:
        Iph = Isc
        try:
            # Protection contre le débordement numérique (overflow) sur Voc
            exp_arg_voc = Voc / (a_test * Vt)
            if exp_arg_voc > 70: continue # Si l'argument est trop grand, on saute cette valeur de 'a'
            Io = Iph / (np.exp(exp_arg_voc) - 1)
        except (OverflowError, ZeroDivisionError):
            continue # En cas d'erreur, on passe à la valeur de 'a' suivante

        erreurs_pour_ce_a = []
        # Pour ce 'a', on boucle sur toutes les valeurs possibles de 'Rs'
        for Rs_test in Rs_candidats:
            try:
                # Calcul de Rsh basé sur le point MPP (Vmp, Imp)
                exp_arg_mpp = (Vmp + Imp * Rs_test) / (a_test * Vt)
                if exp_arg_mpp > 70: # Protection contre l'overflow sur le point MPP
                    erreurs_pour_ce_a.append(np.nan)
                    continue

                den_rsh = Iph - Io * (np.exp(exp_arg_mpp) - 1) - Imp
                
                # On ignore les valeurs physiquement impossibles
                if den_rsh <= 1e-6:
                    erreurs_pour_ce_a.append(np.nan)
                    continue
                
                Rsh_test = (Vmp + Imp * Rs_test) / den_rsh
                if Rsh_test <= 0: # Rsh doit être positive
                    erreurs_pour_ce_a.append(np.nan)
                    continue

                # Test final : on calcule la puissance au MPP avec ce jeu de paramètres
                def f_implicite(I):
                    exp_term = np.exp((Vmp + I * Rs_test) / (a_test * Vt))
                    return Iph - Io * (exp_term - 1) - (Vmp + I * Rs_test) / Rsh_test - I
                
                i_sol, _, success, _ = fsolve(f_implicite, Imp, full_output=True)
                
                if success:
                    p_modele_au_mpp = Vmp * i_sol[0]
                    erreurs_pour_ce_a.append(np.abs(p_modele_au_mpp - Pmax_exp))
                else:
                    erreurs_pour_ce_a.append(np.nan)
            
            except (OverflowError, ZeroDivisionError):
                erreurs_pour_ce_a.append(np.nan)

        # On vérifie si on a trouvé des solutions valides pour ce 'a'
        if all(np.isnan(e) for e in erreurs_pour_ce_a):
            continue

        # On trouve la meilleure erreur pour le 'a' actuel
        meilleur_index_rs = np.nanargmin(erreurs_pour_ce_a)
        erreur_min_pour_ce_a = erreurs_pour_ce_a[meilleur_index_rs]
        
        # On compare avec la meilleure erreur globale trouvée jusqu'à présent
        if erreur_min_pour_ce_a < meilleur_resultat_global["erreur_min"]:
            meilleur_resultat_global["erreur_min"] = erreur_min_pour_ce_a
            meilleur_resultat_global["meilleur_a"] = a_test
            meilleur_resultat_global["meilleur_Rs"] = Rs_candidats[meilleur_index_rs]
    
    # --- Finalisation avec les meilleurs paramètres trouvés ---
    if meilleur_resultat_global["meilleur_a"] is None:
        print("AVERTISSEMENT : Impossible de trouver une solution convergente après recherche exhaustive.")
        return (0, 0, 0, 0, 0, 0)
        
    a_final = meilleur_resultat_global["meilleur_a"]
    Rs_final = meilleur_resultat_global["meilleur_Rs"]

    # On recalcule les paramètres dépendants avec les valeurs finales de 'a' et 'Rs'
    Iph = Isc
    Io = Iph / (np.exp(Voc / (a_final * Vt)) - 1)
    den_rsh = Iph - Io * (np.exp((Vmp + Imp * Rs_final) / (a_final * Vt)) - 1) - Imp
    Rsh_final = (Vmp + Imp * Rs_final) / den_rsh if den_rsh > 0 else np.inf
    
    # Affinage final des paramètres
    Iph_final = ((Rs_final + Rsh_final) / Rsh_final) * Isc if Rsh_final > 0 else Isc
    Io_final = (Iph_final - (Voc / Rsh_final)) / (np.exp(Voc / (a_final * Vt)) - 1) if Rsh_final > 0 else 0

    params_finaux = (Iph_final, Io_final, Rs_final, Rsh_final, a_final, Vt)
    return params_finaux
    
    # ### DÉBUT DU NETTOYAGE ###
    # Le code ci-dessous n'était jamais exécuté à cause du "return" précédent.
    # Il est supprimé pour plus de clarté.
    # ### FIN DU NETTOYAGE ###

def generer_courbe_modele(params, Voc_exp, Isc_exp):
    if not params or params[0] == 0: return np.array([]), np.array([]), np.array([])
    Iph, Io, Rs, Rsh, a, Vt = params
    v_modele = np.linspace(0, Voc_exp * 1.02, 200)
    i_modele = []
    for v in v_modele:
        def f_implicite(I):
            if (v + I * Rs) < 0: return 1e9
            exp_term = np.exp((v + I * Rs) / (a * Vt))
            return Iph - Io * (exp_term - 1) - (v + I * Rs) / Rsh - I
        i_guess = Isc_exp * (1 - v / Voc_exp if Voc_exp > 0 else 1)
        i_sol = fsolve(f_implicite, i_guess)
        i_modele.append(i_sol[0])
    i_modele = np.maximum(0, np.array(i_modele))
    p_modele = v_modele * i_modele
    return v_modele, i_modele, p_modele

# ==============================================================================
# --- FONCTIONS DE PLOTTING (Mises à jour) ---
# ==============================================================================
def plot_comparaison_principale(resultats, config_name, dossier):
    """NOUVEAU : Superpose les données exp, le modèle exp ET le modèle de la fiche technique."""
    data_exp = resultats[config_name]
    data_ds = resultats.get("Fiche Technique") # Récupère les données de la fiche technique
    
    df_exp, (v_m, i_m, p_m), (_, _, Imp, Vmp, Pmax) = data_exp["df_experimental"], data_exp["courbe_modele"], data_exp["points_cles"]
    
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    fig.suptitle(f"Modèle appliqué aux données de la Fiche Technique", fontsize=16)

    # --- Graphique V-I ---
    # axes[0].scatter(df_exp["Tension (V)"], df_exp["Courant (A)"], alpha=0.4, label="Données Expérimentales", color='lightblue')
    # axes[0].plot(v_m, i_m, 'r-', linewidth=2.5, label="Modèle ajusté aux Données Exp.")
    # axes[0].plot(Vmp, Imp, 'ro', markersize=8, label=f"MPP Expérimental ({Pmax:.1f} W)")
    
    if data_ds:
        v_ds, i_ds, _ = data_ds["courbe_modele"]
        axes[0].plot(v_ds, i_ds, 'k--', linewidth=2.5, label="Modèle Fiche Technique (Idéal)")
        axes[0].plot(vmp_ds, imp_ds, 'ko', markersize=8, label=f"MPP Fiche Technique ({pmax_ds:.1f} W)")

    axes[0].set_xlabel("Tension (V)"), axes[0].set_ylabel("Courant (A)"), axes[0].set_title("Caractéristique V-I"), axes[0].grid(True), axes[0].legend()
    axes[0].set_ylim(bottom=0), axes[0].set_xlim(left=0)

    # --- Graphique V-P ---
    # axes[1].scatter(df_exp["Tension (V)"], df_exp["Puissance (W)"], alpha=0.4, label="Données Expérimentales", color='lightgreen')
    # axes[1].plot(v_m, p_m, 'g-', linewidth=2.5, label="Modèle ajusté aux Données Exp.")
    # axes[1].plot(Vmp, Pmax, 'go', markersize=8, label=f"MPP Expérimental ({Pmax:.1f} W)")

    if data_ds:
        v_ds, _, p_ds = data_ds["courbe_modele"]
        axes[1].plot(v_ds, p_ds, 'k--', linewidth=2.5, label="Modèle Fiche Technique (Idéal)")
        axes[1].plot(vmp_ds, pmax_ds, 'ko', markersize=8, label=f"MPP Fiche Technique ({pmax_ds:.1f} W)")
    
    axes[1].set_xlabel("Tension (V)"), axes[1].set_ylabel("Puissance (W)"), axes[1].set_title("Caractéristique V-P"), axes[1].grid(True), axes[1].legend()
    axes[1].set_ylim(bottom=0), axes[1].set_xlim(left=0)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(dossier, f"Fig_5-6_Analyse_Principale_{config_name}.png"))
    plt.close(fig)

def plot_variations_environnementales(resultats_datasheet, dossier):
    """NOUVEAU : Génère les simulations à partir des données STC de la fiche technique."""
    if not resultats_datasheet: return
    params_stc = resultats_datasheet["params"]
    Isc_stc, Voc_stc = isc_ds, voc_ds
    
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    fig.suptitle("Simulation des Variations Environnementales (Basée sur Fiche Technique)", fontsize=16)

    # --- Fig. 11/12: Effet de la Température ---
    temperatures_c = [0, 25, 30, 33]
    for T_c in temperatures_c:
        T_k = T_c + 273.15
        T_ref_k = T_celsius_ds + 273.15
        delta_T = T_c - T_celsius_ds

        Isc_t = Isc_stc * (1 + alpha_Isc_percent * delta_T)
        Voc_t = Voc_stc * (1 + beta_Voc_percent * delta_T)
        
        # On recalcule les paramètres du modèle pour la nouvelle température
        params_t = resoudre_modele_diode(Isc_t, Voc_t, imp_ds, vmp_ds, pmax_ds, Ns, T_c)
        v_sim, i_sim, p_sim = generer_courbe_modele(params_t, Voc_t, Isc_t)
        
        axes[0].plot(v_sim, p_sim, label=f'{T_c}°C')
    axes[0].set_title("Effet de la Température sur la Puissance"), axes[0].set_xlabel("Tension (V)"), axes[0].set_ylabel("Puissance (W)"), axes[0].grid(True), axes[0].legend()

    # --- Fig. 13: Effet de l'Irradiance ---
    irradiances = [1000, 800, 500, 300, 100]
    for G in irradiances:
        # Simplification : Isc proportionnel à G, Voc varie peu
        Isc_g = Isc_stc * (G / 1000.0)
        Voc_g = Voc_stc + 0.05 * np.log(G / 1000.0) # Approximation logarithmique
        
        params_g = resoudre_modele_diode(Isc_g, Voc_g, imp_ds*(G/1000), vmp_ds, pmax_ds*(G/1000), Ns, T_celsius_ds)
        v_sim, i_sim, _ = generer_courbe_modele(params_g, Voc_g, Isc_g)
        axes[1].plot(v_sim, i_sim, label=f'{G} W/m²')
    axes[1].set_title("Effet de l'Irradiance sur la Caractéristique V-I"), axes[1].set_xlabel("Tension (V)"), axes[1].set_ylabel("Courant (A)"), axes[1].grid(True), axes[1].legend()

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(dossier, "Fig_11-12-13_Simulations_Environnementales.png"))
    plt.close(fig)


# ==============================================================================
# --- SCRIPT PRINCIPAL (MODIFIÉ) ---
# ==============================================================================
if __name__ == "__main__":
    # 1. Chargement des données expérimentales
    data_par_config = {"Série": [], "Parallèle": [], "Inconnu": []}
    for filename in os.listdir(logs_directory):
        if not os.path.isfile(os.path.join(logs_directory, filename)): continue
        config = parse_nom_fichier(filename)
        try:
            df = pd.read_csv(os.path.join(logs_directory, filename), sep=';', header=None, names=["Tension (V)", "Courant (A)", "Puissance (W)"])
            for col in df.columns: df[col] = pd.to_numeric(df[col], errors='coerce')
            df.dropna(inplace=True)
            if not df.empty: data_par_config[config].append(df)
        except Exception as e: print(f"Erreur sur {filename}: {e}")

    # 2. Préparation des jeux de données à analyser
    analyses_a_faire = {}
    if data_par_config["Série"]: analyses_a_faire["Série"] = pd.concat(data_par_config["Série"], ignore_index=True)
    if data_par_config["Parallèle"]: analyses_a_faire["Parallèle"] = pd.concat(data_par_config["Parallèle"], ignore_index=True)
    # NOTE: L'analyse "Toutes Données" est retirée car elle mélange des configurations physiques
    # différentes (Série et Parallèle), ce qui rend l'interprétation du modèle ambiguë.

    # 3. Exécution des analyses
    resultats_finaux = {}
    
    # Analyse des données expérimentales
    for config_name, df_analyse in analyses_a_faire.items():
        print(f"\n===== ANALYSE EXPÉRIMENTALE : '{config_name}' =====")
        
        # ### DÉBUT DE LA CORRECTION ###
        # On normalise les données pour qu'elles correspondent à UN SEUL panneau
        # avant de les passer au solveur.
        df_normalise = df_analyse.copy()
        if config_name == "Série":
            # Pour 2 panneaux en série, la tension est doublée. On divise par 2.
            df_normalise["Tension (V)"] /= 2
            df_normalise["Puissance (W)"] /= 2
        elif config_name == "Parallèle":
            # Pour 2 panneaux en parallèle, le courant est doublé. On divise par 2.
            df_normalise["Courant (A)"] /= 2
            df_normalise["Puissance (W)"] /= 2
        
        df_normalise.sort_values(by="Tension (V)", inplace=True)
        
        # On extrait les points caractéristiques des données normalisées
        points_cles_normalises = extraire_points_caracteristiques(df_normalise)
        
        # On résout le modèle pour un seul panneau (avec Ns=60)
        params = resoudre_modele_diode(*points_cles_normalises, Ns, T_celsius_exp)
        
        # On génère la courbe du modèle pour un seul panneau
        v_norm, i_norm, p_norm = generer_courbe_modele(params, points_cles_normalises[1], points_cles_normalises[0])
        
        # On dé-normalise la courbe du modèle pour la faire correspondre aux données expérimentales brutes
        v_final, i_final, p_final = v_norm, i_norm, p_norm
        if config_name == "Série":
            v_final = v_norm * 2
            p_final = p_norm * 2
        elif config_name == "Parallèle":
            i_final = i_norm * 2
            p_final = p_norm * 2
            
        # On stocke les données brutes (df_analyse) et le modèle dé-normalisé
        resultats_finaux[config_name] = {
            "df_experimental": df_analyse, 
            "points_cles": extraire_points_caracteristiques(df_analyse), # Points clés des vraies mesures
            "params": params, 
            "courbe_modele": (v_final, i_final, p_final)
        }
        # ### FIN DE LA CORRECTION ###


    # NOUVEAU : Analyse théorique de la fiche technique
    print(f"\n===== ANALYSE THÉORIQUE : 'Fiche Technique' =====")
    params_ds = resoudre_modele_diode(isc_ds, voc_ds, imp_ds, vmp_ds, pmax_ds, Ns, T_celsius_ds)
    v_ds, i_ds, p_ds = generer_courbe_modele(params_ds, voc_ds, isc_ds)
    resultats_finaux["Fiche Technique"] = {"df_experimental": pd.DataFrame(), "points_cles": (isc_ds, voc_ds, imp_ds, vmp_ds, pmax_ds), "params": params_ds, "courbe_modele": (v_ds, i_ds, p_ds)}

    # 4. Génération des graphiques
    if not resultats_finaux:
        print("Aucune donnée pour générer les graphiques.")
    else:
        # Génère les graphiques comparatifs pour chaque jeu de données expérimental
        for config_name in analyses_a_faire.keys():
            print(f"Génération du graphique comparatif pour '{config_name}'...")
            plot_comparaison_principale(resultats_finaux, config_name, output_directory)
        
        # Génère les simulations environnementales à partir des données de la fiche technique
        print("Génération des graphiques de simulation...")
        plot_variations_environnementales(resultats_finaux.get("Fiche Technique"), output_directory)
        
        print(f"\nTerminé ! Tous les graphiques ont été enregistrés dans : '{output_directory}'")