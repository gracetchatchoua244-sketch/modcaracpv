% =========================================================================
% SCRIPT POUR LE TRACÉ PROFESSIONNEL DES RÉSULTATS DE SIMULATION SIMULINK
% (Style sobre, figures séparées, syntaxe .signals.values)
% =========================================================================
% Assurez-vous d'avoir exécuté la simulation Simulink au préalable
% et que la variable 'out' existe dans l'espace de travail (Workspace).
%% --- 1. Extraction et Nettoyage des Données ---
disp('Extraction des données de la simulation...');
% Utilisation de la syntaxe .signals.values
try
voltage_sim = out.voltage.signals.values;
current_sim = out.current.signals.values;
power_sim = out.power.signals.values;
catch ME
error('Assurez-vous que la variable "out" et ses champs .signals.values existent. Erreur: %s', ME.message);
end
% Nettoyer les données
valid_indices = isfinite(voltage_sim) & isfinite(current_sim) & isfinite(power_sim);
voltage_sim = voltage_sim(valid_indices);
current_sim = current_sim(valid_indices);
power_sim = power_sim(valid_indices);
%% --- 2. Détermination des Points Caractéristiques ---
disp('Détermination des points caractéristiques...');
[P_max, mpp_index] = max(power_sim);
V_mp = voltage_sim(mpp_index);
I_mp = current_sim(mpp_index);
[~, voc_index] = min(abs(current_sim));
V_oc = voltage_sim(voc_index);
[~, isc_index] = min(abs(voltage_sim));
I_sc = current_sim(isc_index);
%% --- 3. Création de la Figure I-V ---
disp('Création du graphique I-V...');
fig_iv = figure('Name', 'Caractéristique I-V', 'NumberTitle', 'off');
plot(voltage_sim, current_sim, '-', 'LineWidth', 2, 'DisplayName', 'Courbe I-V simulée');
hold on;
% Marquer les points clés
plot(V_oc, 0, 'o', 'MarkerSize', 8, 'MarkerEdgeColor', 'k', 'MarkerFaceColor', [0.8 0 0], 'DisplayName', 'V_{oc}');
plot(0, I_sc, 'o', 'MarkerSize', 8, 'MarkerEdgeColor', 'k', 'MarkerFaceColor', [0 0.6 0], 'DisplayName', 'I_{sc}');
plot(V_mp, I_mp, 's', 'MarkerSize', 10, 'MarkerEdgeColor', 'k', 'MarkerFaceColor', 'y', 'DisplayName', 'MPP');
% Annotations
text(V_oc * 0.98, 0.05 * I_sc, sprintf('V_{oc} = %.2f V', V_oc), 'HorizontalAlignment', 'right', 'FontSize', 11, 'FontWeight', 'bold');
text(0.05 * V_oc, I_sc * 0.98, sprintf('I_{sc} = %.2f A', I_sc), 'VerticalAlignment', 'top', 'FontSize', 11, 'FontWeight', 'bold');
text(V_mp, I_mp, sprintf('  MPP\n  (%.2f V, %.2f A)', V_mp, I_mp), 'VerticalAlignment', 'bottom', 'HorizontalAlignment', 'left', 'FontSize', 11, 'FontWeight', 'bold');
% Mise en forme
title('Caractéristique Courant-Tension (I-V) Simulée', 'FontSize', 14);
xlabel('Tension (V)', 'FontSize', 12);
ylabel('Courant (A)', 'FontSize', 12);
grid on;
legend('show', 'Location', 'southwest');
ax = gca;
ax.FontSize = 11;
hold off;
%% --- 4. Création de la Figure P-V ---
disp('Création du graphique P-V...');
fig_pv = figure('Name', 'Caractéristique P-V', 'NumberTitle', 'off');
% Utiliser une couleur différente (style MATLAB par défaut)
plot(voltage_sim, power_sim, '-', 'Color', [0.8500 0.3250 0.0980], 'LineWidth', 2, 'DisplayName', 'Courbe P-V simulée');
hold on;
% Marquer le point clé
plot(V_mp, P_max, 's', 'MarkerSize', 10, 'MarkerEdgeColor', 'k', 'MarkerFaceColor', 'y', 'DisplayName', 'MPP');
% Lignes pointillées
plot([V_mp, V_mp], [0, P_max], 'k--', 'LineWidth', 1);
plot([0, V_mp], [P_max, P_max], 'k--', 'LineWidth', 1);
% Annotations
text(V_mp, P_max, sprintf('  MPP = %.2f W', P_max), 'VerticalAlignment', 'bottom', 'HorizontalAlignment', 'left', 'FontSize', 11, 'FontWeight', 'bold');
% Mise en forme
title('Caractéristique Puissance-Tension (P-V) Simulée', 'FontSize', 14);
xlabel('Tension (V)', 'FontSize', 12);
ylabel('Puissance (W)', 'FontSize', 12);
grid on;
legend('show', 'Location', 'southeast');
ax = gca;
ax.FontSize = 11;
hold off;
%% --- 5. Sauvegarde des Figures ---
output_folder = 'images';
if ~exist(output_folder, 'dir')
mkdir(output_folder);
end
saveas(fig_iv, fullfile(output_folder, 'simulink_results_iv.png'));
saveas(fig_pv, fullfile(output_folder, 'simulink_results_pv.png'));
disp(['Graphiques sauvegardés avec succès dans le dossier : ' output_folder]);