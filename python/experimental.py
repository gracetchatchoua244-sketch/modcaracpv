import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import fsolve
from scipy.interpolate import interp1d

# ==============================================================================
# --- CONFIGURATION ---
# ==============================================================================
Ns = 50
T_celsius = 22.4
logs_directory = "logs-curve"
output_directory = "results4"
os.makedirs(output_directory, exist_ok=True)
k = 1.380649e-23
q = 1.60217663e-19

# Pour le calcul de l'erreur, n'utiliser que ce pourcentage des données
ERROR_ANALYSIS_SAMPLE_PERCENTAGE = 80
# Pour la configuration 'Série', n'afficher que ce pourcentage de points pour la clarté
SERIES_DISPLAY_SAMPLE_PERCENTAGE = 100


# ==============================================================================
# --- FONCTIONS D'ANALYSE (inchangées) ---
# ==============================================================================

def parse_nom_fichier(filename):
    name_upper = filename.upper()
    if '-S.LOG' in name_upper: return "Série"
    if '-P.LOG' in name_upper: return "Parallèle"
    return "Inconnu"

def extraire_points_caracteristiques(dataframe: pd.DataFrame):
    if dataframe.empty: return 0, 0, 0, 0, 0
    dataframe['Puissance (W)'] = pd.to_numeric(dataframe['Puissance (W)'], errors='coerce')
    dataframe['Courant (A)'] = pd.to_numeric(dataframe['Courant (A)'], errors='coerce')
    dataframe['Tension (V)'] = pd.to_numeric(dataframe['Tension (V)'], errors='coerce')
    dataframe = dataframe.dropna()
    mpp_row = dataframe.loc[dataframe['Puissance (W)'].idxmax()]
    Vmp_exp, Imp_exp, Pmax_exp = mpp_row['Tension (V)'], mpp_row['Courant (A)'], mpp_row['Puissance (W)']
    voc_row = dataframe.iloc[(dataframe['Courant (A)']).abs().argsort()[:1]]
    Voc_exp = voc_row['Tension (V)'].values[0]
    isc_row = dataframe.iloc[(dataframe['Tension (V)']).abs().argsort()[:1]]
    Isc_exp = isc_row['Courant (A)'].values[0]
    return Isc_exp, Voc_exp, Imp_exp, Vmp_exp, Pmax_exp

def resoudre_modele_diode(Isc, Voc, Imp, Vmp, Pmax_exp, Ns, T_celsius):
    if Pmax_exp == 0 or Isc <= 0 or Voc <= 0: return (0,)*6, None
    T_kelvin = T_celsius + 273.15
    Vt = Ns * k * T_kelvin / q
    a_candidats = np.linspace(1.0, 1.8, 1000)
    Rs_candidats = np.linspace(0, Voc/Isc if Isc > 0 else 0.1, 1000)
    meilleurs_resultats_globaux = {"erreur_min": np.inf, "meilleur_a": None, "meilleur_Rs": None}
    print("Recherche du meilleur couple (a, Rs)...")
    for a_test in a_candidats:
        Iph = Isc
        exp_arg_voc = Voc / (a_test * Vt)
        if exp_arg_voc > 70: continue
        Io = Iph / (np.exp(exp_arg_voc) - 1)
        if Io <= 0: continue
        erreurs_rs = []
        for Rs_test in Rs_candidats:
            den_rsh_exp_arg = (Vmp + Imp * Rs_test) / (a_test * Vt)
            if den_rsh_exp_arg > 70:
                erreurs_rs.append(np.nan)
                continue
            den_rsh = Iph - Io * (np.exp(den_rsh_exp_arg) - 1) - Imp
            if den_rsh <= 1e-9:
                erreurs_rs.append(np.nan)
                continue
            Rsh_test = (Vmp + Imp * Rs_test) / den_rsh
            if Rsh_test <= 0:
                 erreurs_rs.append(np.nan)
                 continue
            def f_implicite(I):
                exp_term = np.exp((Vmp + I * Rs_test) / (a_test * Vt))
                return Iph - Io * (exp_term - 1) - (Vmp + I * Rs_test) / Rsh_test - I
            i_sol, _, success, _ = fsolve(f_implicite, Imp, full_output=True)
            p_modele_au_mpp = Vmp * (i_sol[0] if success else 0)
            erreurs_rs.append(np.abs(p_modele_au_mpp - Pmax_exp))
        if all(np.isnan(v) for v in erreurs_rs): continue
        meilleur_index_rs = np.nanargmin(erreurs_rs)
        erreur_min_pour_a = erreurs_rs[meilleur_index_rs]
        if erreur_min_pour_a < meilleurs_resultats_globaux["erreur_min"]:
            meilleurs_resultats_globaux.update({
                "erreur_min": erreur_min_pour_a,
                "meilleur_a": a_test,
                "meilleur_Rs": Rs_candidats[meilleur_index_rs]
            })
    if meilleurs_resultats_globaux["meilleur_a"] is None:
        print("AVERTISSEMENT : Impossible de trouver une solution convergente.")
        return (0,)*6, None
    a_final, Rs_final = meilleurs_resultats_globaux["meilleur_a"], meilleurs_resultats_globaux["meilleur_Rs"]
    Iph = Isc
    Io = Iph / (np.exp(Voc / (a_final * Vt)) - 1)
    den_rsh = Iph - Io * (np.exp((Vmp + Imp * Rs_final) / (a_final * Vt)) - 1) - Imp
    Rsh_final = (Vmp + Imp * Rs_final) / den_rsh if den_rsh > 0 else np.inf
    Iph_final = Isc * (1 + Rs_final / Rsh_final) if Rsh_final > 0 else Isc
    Io_final = (Iph_final - Voc / Rsh_final) / (np.exp(Voc / (a_final * Vt)) - 1) if Rsh_final > 0 else 0
    params_finaux = (Iph_final, Io_final, Rs_final, Rsh_final, a_final, Vt)
    return params_finaux, None

def generer_courbe_modele_final(params, Voc_exp, Isc_exp):
    if not params or params[0] == 0: return np.array([]), np.array([]), np.array([])
    Iph, Io, Rs, Rsh, a, Vt = params
    v_modele = np.linspace(0, Voc_exp * 1.02, 200)
    i_modele = []
    for v in v_modele:
        def f_implicite(I):
            if (v + I * Rs) < 0: return 1e9
            arg_exp = (v + I * Rs) / (a * Vt)
            if arg_exp > 70: return -1e9
            exp_term = np.exp(arg_exp)
            return Iph - Io * (exp_term - 1) - (v + I * Rs) / Rsh - I
        i_guess = Isc_exp * (1 - v / Voc_exp if Voc_exp > 0 else 1)
        i_sol = fsolve(f_implicite, i_guess)
        i_modele.append(i_sol[0])
    i_modele = np.maximum(0, np.array(i_modele))
    p_modele = v_modele * i_modele
    return v_modele, i_modele, p_modele


# ==============================================================================
# --- FONCTIONS DE PLOTTING ---
# ==============================================================================

def sample_data_for_plotting(df_exp, config_name):
    """Échantillonne les données pour une meilleure lisibilité."""
    if config_name == "Série" and len(df_exp) > 0:
        return df_exp.sample(frac=SERIES_DISPLAY_SAMPLE_PERCENTAGE / 100.0).sort_values(by="Tension (V)")
    return df_exp

# --- GRAPHIQUE 1: V-I (IMAGE SÉPARÉE) ---
def plot_VI_curve_full(resultats, config_name, dossier):
    data = resultats[config_name]
    df_exp, (v_m, i_m, _), (_, _, Imp, Vmp, Pmax) = data["df_experimental"], data["courbe_modele"], data["points_cles"]
    df_to_plot = sample_data_for_plotting(df_exp, config_name)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_title(f"Caractéristique V-I ({config_name})", fontsize=16)
    ax.scatter(df_to_plot["Tension (V)"], df_to_plot["Courant (A)"], alpha=0.6, label="Mesures")
    ax.plot(v_m, i_m, 'r-', linewidth=2.5, label="Modèle")
    ax.plot(Vmp, Imp, 'ko', markersize=8, label=f"MPP ({Pmax:.1f} W)", c='red')
    ax.set_xlabel("Tension (V)"), ax.set_ylabel("Courant (A)"), ax.grid(True), ax.legend()
    ax.plot([Vmp, Vmp], [0, Imp], color='gray', linestyle='--', linewidth=1)
    ax.plot([0, Vmp], [Imp, Imp], color='gray', linestyle='--', linewidth=1)
    ax.text(Vmp, ax.get_ylim()[0]*0.95, f'{Vmp:.2f} V', ha='center', va='top', fontsize=10)
    ax.text(ax.get_xlim()[0]*0.95, Imp, f'{Imp:.2f} A', ha='left', va='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(dossier, f"Fig_5_Caracteristique_VI_{config_name}.png"))
    plt.close(fig)

# --- GRAPHIQUE 2: V-P (IMAGE SÉPARÉE) ---
def plot_VP_curve_full(resultats, config_name, dossier):
    data = resultats[config_name]
    df_exp, (v_m, _, p_m), (_, _, _, Vmp, Pmax) = data["df_experimental"], data["courbe_modele"], data["points_cles"]
    df_to_plot = sample_data_for_plotting(df_exp, config_name)

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_title(f"Caractéristique V-P ({config_name})", fontsize=16)
    ax.scatter(df_to_plot["Tension (V)"], df_to_plot["Puissance (W)"], alpha=0.6, label="Mesures")
    ax.plot(v_m, p_m, 'r-', linewidth=2.5, label="Modèle")
    ax.plot(Vmp, Pmax, 'ko', markersize=8, label=f"MPP ({Pmax:.1f} W)")
    ax.set_xlabel("Tension (V)"), ax.set_ylabel("Puissance (W)"), ax.grid(True), ax.legend()
    ax.plot([Vmp, Vmp], [0, Pmax], color='gray', linestyle='--', linewidth=1)
    ax.plot([0, Vmp], [Pmax, Pmax], color='gray', linestyle='--', linewidth=1)
    ax.text(Vmp, ax.get_ylim()[0]*0.95, f'{Vmp:.2f} V', ha='center', va='top', fontsize=10)
    ax.text(ax.get_xlim()[0]*0.95, Pmax, f'{Pmax:.2f} W', ha='left', va='center', fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(dossier, f"Fig_6_Caracteristique_VP_{config_name}.png"))
    plt.close(fig)

# --- GRAPHIQUE 3: V-I ET V-P (CÔTE À CÔTE) ---
def plot_VI_VP_side_by_side(resultats, config_name, dossier):
    data = resultats[config_name]
    df_exp, (v_m, i_m, p_m), (_, _, Imp, Vmp, Pmax) = data["df_experimental"], data["courbe_modele"], data["points_cles"]
    df_to_plot = sample_data_for_plotting(df_exp, config_name)

    fig, axes = plt.subplots(1, 2, figsize=(20, 9))
    fig.suptitle(f"Caractéristiques V-I et V-P - Configuration '{config_name}'", fontsize=18)

    # Axe de gauche : V-I
    ax1 = axes[0]
    ax1.scatter(df_to_plot["Tension (V)"], df_to_plot["Courant (A)"], alpha=0.6, label="Mesures")
    ax1.plot(v_m, i_m, 'r-', linewidth=2.5, label="Modèle")
    ax1.plot(Vmp, Imp, 'ko', markersize=8, label=f"MPP")
    ax1.plot([Vmp, Vmp], [0, Imp], color='gray', linestyle='--', linewidth=1)
    ax1.plot([0, Vmp], [Imp, Imp], color='gray', linestyle='--', linewidth=1)
    ax1.text(Vmp, ax1.get_ylim()[0]*0.95, f'{Vmp:.2f} V', ha='center', va='top')
    ax1.text(ax1.get_xlim()[0]*0.95, Imp, f'{Imp:.2f} A', ha='left', va='center')
    ax1.set_title("Caractéristique V-I", fontsize=14)
    ax1.set_xlabel("Tension (V)"), ax1.set_ylabel("Courant (A)"), ax1.grid(True), ax1.legend()

    # Axe de droite : V-P
    ax2 = axes[1]
    ax2.scatter(df_to_plot["Tension (V)"], df_to_plot["Puissance (W)"], alpha=0.6, label="Mesures")
    ax2.plot(v_m, p_m, 'r-', linewidth=2.5, label="Modèle")
    ax2.plot(Vmp, Pmax, 'ko', markersize=8, label=f"MPP")
    ax2.plot([Vmp, Vmp], [0, Pmax], color='gray', linestyle='--', linewidth=1)
    ax2.plot([0, Vmp], [Pmax, Pmax], color='gray', linestyle='--', linewidth=1)
    ax2.text(Vmp, ax2.get_ylim()[0]*0.95, f'{Vmp:.2f} V', ha='center', va='top')
    ax2.text(ax2.get_xlim()[0]*0.95, Pmax, f'{Pmax:.2f} W', ha='left', va='center')
    ax2.set_title("Caractéristique V-P", fontsize=14)
    ax2.set_xlabel("Tension (V)"), ax2.set_ylabel("Puissance (W)"), ax2.grid(True), ax2.legend()
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(dossier, f"Fig_7_Caracteristiques_Combinees_{config_name}.png"))
    plt.close(fig)

# --- Autres graphiques (inchangés) ---
def plot_erreur_absolue(resultats, config_name, dossier):
    data = resultats[config_name]
    df_exp_full, (v_m, i_m, p_m) = data["df_experimental"], data["courbe_modele"]
    if len(v_m) < 2 or df_exp_full.empty: return
    df_exp_sample = df_exp_full.sample(frac=ERROR_ANALYSIS_SAMPLE_PERCENTAGE / 100.0)
    df_exp_sample.sort_values('Tension (V)', inplace=True)
    f_interp_i = interp1d(v_m, i_m, bounds_error=False, fill_value="extrapolate")
    f_interp_p = interp1d(v_m, p_m, bounds_error=False, fill_value="extrapolate")
    i_modele_interp = f_interp_i(df_exp_sample["Tension (V)"])
    p_modele_interp = f_interp_p(df_exp_sample["Tension (V)"])
    erreur_i, erreur_p = np.abs(df_exp_sample["Courant (A)"] - i_modele_interp), np.abs(df_exp_sample["Puissance (W)"] - p_modele_interp)
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    fig.suptitle("Analyse de l'Erreur Absolue", fontsize=16)
    axes[0].plot(df_exp_sample["Tension (V)"], erreur_i, alpha=1.0)
    axes[0].set_title("Erreur Absolue sur le Courant"), axes[0].set_xlabel("Tension (V)"), axes[0].set_ylabel("|I_mesure - I_mod| (A)"), axes[0].grid(True)
    axes[1].plot(df_exp_sample["Tension (V)"], erreur_p, alpha=1.0)
    axes[1].set_title("Erreur Absolue sur la Puissance"), axes[1].set_xlabel("Tension (V)"), axes[1].set_ylabel("|P_mesure - P_mod| (W)"), axes[1].grid(True)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(dossier, f"Fig_9-10_Erreur_Absolue_{config_name}.png"))
    plt.close(fig)

def plot_variations_temperature_et_irradiance(dossier):
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    fig.suptitle("Modélisation des Variations Environnementales (Exemple Conceptuel)", fontsize=16)
    axes[0].set_title("Fig. 11/12: Effet de la Température"), axes[0].text(0.5, 0.5, "Données de coefficients de température requises.", ha='center', va='center', fontsize=12, bbox=dict(facecolor='yellow', alpha=0.5))
    axes[0].set_xlabel("Tension (V)"), axes[0].set_ylabel("Courant (A) / Puissance (W)")
    axes[1].set_title("Fig. 13: Effet de l'Irradiance"), axes[1].text(0.5, 0.5, "Données d'irradiance (G) requises.", ha='center', va='center', fontsize=12, bbox=dict(facecolor='yellow', alpha=0.5))
    axes[1].set_xlabel("Tension (V)"), axes[1].set_ylabel("Courant (A)")
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(dossier, "Fig_11-12-13_Concept_Temp-Irradiance.png"))
    plt.close(fig)


# ==============================================================================
# --- SCRIPT PRINCIPAL ---
# ==============================================================================
if __name__ == "__main__":
    data_par_config = {"Série": [], "Parallèle": [], "Inconnu": []}
    for filename in os.listdir(logs_directory):
        if not os.path.isfile(os.path.join(logs_directory, filename)): continue
        config = parse_nom_fichier(filename)
        try:
            df = pd.read_csv(os.path.join(logs_directory, filename), sep=';', header=None, names=["Tension (V)", "Courant (A)", "Puissance (W)"])
            df.dropna(inplace=True)
            if not df.empty: data_par_config[config].append(df)
        except Exception as e: print(f"Erreur sur {filename}: {e}")

    analyses_a_faire = {}
    if data_par_config["Série"]: analyses_a_faire["Série"] = pd.concat(data_par_config["Série"], ignore_index=True)
    if data_par_config["Parallèle"]: analyses_a_faire["Parallèle"] = pd.concat(data_par_config["Parallèle"], ignore_index=True)
    df_all = [df for dfs in data_par_config.values() for df in dfs if dfs]
    if df_all: analyses_a_faire["Série_et_Parallèle"] = pd.concat(df_all, ignore_index=True)

    resultats_finaux = {}
    for config_name, df_analyse in analyses_a_faire.items():
        print(f"\n===== DÉBUT DE L'ANALYSE pour '{config_name}' =====")
        points_cles = extraire_points_caracteristiques(df_analyse)
        Isc_exp, Voc_exp, _, _, Pmax_exp = points_cles
        print(f"Points Clés : Isc={Isc_exp:.2f}A, Voc={Voc_exp:.2f}V, Pmax={Pmax_exp:.2f}W")
        if Isc_exp > 0:
            df_analyse = pd.concat([pd.DataFrame([{'Tension (V)': 0, 'Courant (A)': Isc_exp, 'Puissance (W)': 0}]), df_analyse], ignore_index=True)
        df_analyse.sort_values(by="Tension (V)", inplace=True)
        df_analyse.drop_duplicates(subset=["Tension (V)"], keep='first', inplace=True)
        params, _ = resoudre_modele_diode(*points_cles, Ns, T_celsius)
        print(f"Paramètres Modèle : Iph={params[0]:.3f}A, Io={params[1]*1e6:.3f}µA, Rs={params[2]:.3f}Ω, Rsh={params[3]:.1f}Ω, a={params[4]:.2f}")
        v_final, i_final, p_final = generer_courbe_modele_final(params, Voc_exp, Isc_exp)
        resultats_finaux[config_name] = {
            "df_experimental": df_analyse, "points_cles": points_cles, "params": params,
            "courbe_modele": (v_final, i_final, p_final)
        }
        print(f"===== FIN DE L'ANALYSE pour '{config_name}' =====\n")

    if not resultats_finaux:
        print("Aucune donnée valide pour générer les graphiques.")
    else:
        for config_name in resultats_finaux.keys():
            print(f"Génération des graphiques pour '{config_name}'...")
            
            # APPEL DES 3 FONCTIONS DE TRACÉ
            plot_VI_curve_full(resultats_finaux, config_name, output_directory)
            plot_VP_curve_full(resultats_finaux, config_name, output_directory)
            plot_VI_VP_side_by_side(resultats_finaux, config_name, output_directory)
            
            plot_erreur_absolue(resultats_finaux, config_name, output_directory)
        
        plot_variations_temperature_et_irradiance(output_directory)
        print(f"\nTerminé ! Tous les graphiques ont été enregistrés dans le dossier : '{output_directory}'")