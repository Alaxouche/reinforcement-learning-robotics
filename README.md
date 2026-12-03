# Reinforcement Learning Robotics

## Étude : imiter la Q-table avec un réseau Keras

La Q-table de référence est dans `experiences/q_tables/meilleure_q_9.npy`.
Le script la charge sans la modifier ni relancer le Q-learning.

Depuis la racine du dépôt :

    py -m pip install -r requirements.txt
    py -m experiences.reseau_bras

### Protocole expérimental

Les 1294 états non terminaux du bras constituent les exemples supervisés.
Chaque état est représenté par quatre entrées : cos(theta1), sin(theta1),
cos(theta2), sin(theta2). L'étiquette est l'indice de la meilleure action
`argmax(Q[s])` et non les neuf valeurs de Q.

Le seul réseau conservé possède deux couches cachées de 16 neurones (ReLU)
et neuf sorties softmax. Il utilise Adam et l'entropie croisée catégorielle.

Les états sont mélangés (graine 42), puis répartis en 1035 exemples
d'entraînement (80 %) et 259 exemples de validation (20 %).
L'entraînement dure 400 époques. À chaque époque, le gradient est calculé
sur les 1035 états d'entraînement en une seule fois (gradient complet),
puis Adam effectue une seule mise à jour des paramètres, soit 400 au total.
La loss et l'accuracy d'entraînement de Keras sont mesurées avant cette
mise à jour ; les mesures de validation sont calculées après.
Les états de validation ne servent jamais à modifier les poids.
Le modèle sauvegardé est celui entraîné sur les 80 %, sans second entraînement.
Le minimum de la perte de validation est affiché à titre indicatif ;
le modèle sauvegardé reste celui de la dernière époque.

### Quatre graphiques automatiques

Dans `experiences/resultats_reseau/` :

1. `1_precision_entrainement.png` : accuracy d'entraînement et de validation ;
2. `2_perte_entrainement.png` : loss d'entraînement et de validation ;
3. `3_evolution_cout.png` : coût moyen du pilotage en fonction des époques ;
4. `4_evolution_reussite.png` : taux de réussite du pilotage en fonction des époques.

Les deux premières courbes mesurent l'imitation de la Q-table. Pour les deux
suivantes, le réseau est évalué avant l'apprentissage (époque 0), puis toutes
les 10 époques, sans modifier ses paramètres. À chaque mesure, 30 trajectoires
par état initial sont simulées, soit 38 820 trajectoires. Les mêmes nombres
aléatoires (graine 2026) sont réutilisés par trajectoire et par mouvement afin
de faciliter la comparaison entre époques. Le coût vaut le nombre de mouvements
si la cible est atteinte en 50 mouvements au plus, sinon 51. Les courbes
distinguent les départs d'entraînement et de validation ; la ligne horizontale
est la performance globale de la Q-table, calculée une seule fois.
Le fichier `evolution_pilotage.csv` contient les résultats par époque, par
politique et par ensemble (entraînement, validation, global), y compris les
références Q propres à chaque ensemble. Aucun jeu de test indépendant n'est
défini. Les trajectoires peuvent traverser les deux ensembles.

Le modèle est sauvegardé dans `experiences/modeles_reseau/bras_trigo.keras`.
Relancer l'entraînement avant l'animation pour remplacer tout ancien modèle.

## Évaluation finale complémentaire : Q-table contre réseau

Après avoir entraîné le réseau à 400 époques, on peut aussi produire les
histogrammes de comparaison finale sans relancer l'apprentissage :

    py -m experiences.evaluer_reseau

Le script charge le modèle sauvegardé (sans vérifier son nombre d'époques)
et la Q-table de référence. Aucun paramètre n'est modifié. Il reproduit
le partage 80/20 de l'entraînement avec la même graine et compare les deux
politiques sur les mêmes états initiaux. Une trajectoire déterministe par
départ pour Q, et 30 trajectoires indépendantes par départ pour le réseau
(tirage softmax à chaque mouvement, graine 2026).
Arrêt à la cible ou après 50 mouvements ; coût 51 en cas d'échec.
Les groupes sont définis par les états initiaux : les trajectoires peuvent
traverser des états des deux ensembles. La validation n'est pas un test
indépendant, puisqu'elle a servi au choix du nombre d'époques.

Dans `experiences/resultats_reseau/` :

- `3_comparaison_reussite.png` : taux de réussite en entraînement, validation et global ;
- `4_comparaison_cout.png` : coût moyen pénalisé pour les mêmes groupes ;
- `comparaison_pilotage.csv` : résultats numériques et effectifs.

Options : `--repetitions 100`, `--seed 2027`, `--sans-affichage`.

## Q-learning historique

    py -m experiences.suivi_apprentissage
    py -m experiences.animation_bras

## Animation : Q-table et réseau trigonométrique

Deux bras partent de la même position : la Q-table choisit sa meilleure
action et le réseau choisit une action par tirage selon les neuf probabilités
softmax à chaque mouvement. Les trajectoires sont limitées à 50 mouvements.

    py -m experiences.comparer_trajectoires
    py -m experiences.comparer_trajectoires --theta1 120 --theta2 70
    py -m experiences.comparer_trajectoires --aleatoire --seed 10
    py -m experiences.comparer_trajectoires --gif --sans-affichage

Le GIF est créé dans `experiences/animations/comparaison_trajectoires.gif`.
L'animation ne lance aucun entraînement et ne modifie pas la Q-table.
