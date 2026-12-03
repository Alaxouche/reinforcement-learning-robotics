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
L'entraînement dure 2 550 époques. À chaque époque, le gradient est calculé
sur les 1035 états d'entraînement en une seule fois (gradient complet),
puis Adam effectue une seule mise à jour des paramètres, soit 2 550 au total.
La loss et l'accuracy d'entraînement de Keras sont mesurées avant cette
mise à jour ; les mesures de validation sont calculées après.
Les états de validation ne servent jamais à modifier les poids.
Le modèle sauvegardé est celui entraîné sur les 80 %, sans second entraînement.
Le minimum de la perte de validation est affiché à titre indicatif ;
le modèle sauvegardé reste celui de la dernière époque.

### Deux graphiques automatiques

Dans `experiences/resultats_reseau/` :

1. `1_precision_entrainement.png` : accuracy d'entraînement et de validation ;
2. `2_perte_entrainement.png` : loss d'entraînement et de validation.

Ces courbes mesurent l'imitation de la Q-table, pas le taux de réussite
des trajectoires. Aucun jeu de test indépendant n'est encore défini.

Le modèle est sauvegardé dans `experiences/modeles_reseau/bras_trigo.keras`.
Relancer l'entraînement avant l'animation pour remplacer tout ancien modèle.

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
