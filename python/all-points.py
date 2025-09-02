import os
import pandas as pd
import matplotlib.pyplot as plt

# --- CONFIGURATION ---
# Dossier contenant vos fichiers de log
logs_directory = "logs-curve"
# Dossier où le graphique sera enregistré
output_directory = "resultats_graphiques55"

# S'assurer que le dossier de sortie existe
os.makedirs(output_directory, exist_ok=True)

# --- LECTURE ET AGRÉGATION DES DONNÉES ---
all_data_frames = []

print(f"Recherche des fichiers .log dans '{logs_directory}'...")

# Parcourir tous les fichiers dans le dossier spécifié
for filename in os.listdir(logs_directory):
    # Ne traiter que les fichiers se terminant par -S.log ou -P.log (insensible à la casse)
    if filename.upper().endswith(('-S.LOG', '-P.LOG')):
        file_path = os.path.join(logs_directory, filename)
        print(f"  -> Lecture du fichier : {filename}")
        try:
            # Lire le fichier CSV avec un séparateur point-virgule
            df = pd.read_csv(
                file_path,
                sep=';',
                header=None,
                names=["Tension (V)", "Courant (A)", "Puissance (W)"]
            )
            # S'assurer que les données sont numériques, ignorer les lignes invalides
            for col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            df.dropna(inplace=True)

            # Ajouter le DataFrame nettoyé à notre liste
            if not df.empty:
                all_data_frames.append(df)
        except Exception as e:
            print(f"    /!\\ Erreur lors de la lecture de {filename}: {e}")

# --- CRÉATION DU GRAPHIQUE ---
if not all_data_frames:
    print("\nAucune donnée valide n'a été trouvée. Le graphique ne sera pas généré.")
else:
    print("\nCréation du graphique...")
    # Concaténer tous les DataFrames en un seul
    combined_df = pd.concat(all_data_frames, ignore_index=True)

    # Initialiser la figure
    fig, ax = plt.subplots(figsize=(10, 7))
    # Tracer tous les points en utilisant un nuage de points (scatter plot)
    ax.scatter(
        combined_df["Tension (V)"],
        combined_df["Puissance (W)"],
        alpha=0.6, # Un peu de transparence pour voir la densité
        s=10       # Petite taille pour les points
    )

    # --- PERSONNALISATION POUR CACHER LES VALEURS DES AXES ---
    
    # Mettre des étiquettes pour le contexte, mais sans chiffres
    ax.set_xlabel("Tension", fontsize=12)
    ax.set_ylabel("Courant", fontsize=12)
    ax.set_title("Visualisation de tous les points de mesure (Série et Parallèle)", fontsize=14)

    # Cacher les graduations (les petites barres)
    ax.tick_params(axis='both', which='both', length=0)
    
    # Cacher les étiquettes des graduations (les nombres)
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    
    # Ajouter une grille pour une meilleure lisibilité
    ax.grid(True, linestyle='--', alpha=0.5)
    
    # Ajuster la mise en page
    plt.tight_layout()
    
    # Enregistrer le graphique
    output_path = os.path.join(output_directory, "graphique_points_bruts.png")
    plt.savefig(output_path)
    plt.close(fig)

    print(f"\nTerminé ! Le graphique a été enregistré ici : '{output_path}'")