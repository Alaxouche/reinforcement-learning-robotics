# Reinforcement Learning Robotics

## Parties 1 et 2 — Construire et comparer deux acteurs

La Q-table de référence est dans `experiences/q_tables/meilleure_q_9.npy`.
Elle est chargée sans être modifiée ni relancer le Q-learning.

Depuis la racine du dépôt :

    py -m pip install -r requirements.txt
    py -m experiences.reseau_bras

### Apprentissage des acteurs

Les 1294 états non terminaux du bras constituent tous les exemples supervisés.
Chaque état est représenté par quatre entrées : cos(theta1), sin(theta1),
cos(theta2), sin(theta2). L'étiquette est une action optimale choisie par
`argmax(Q[s])`.

Architecture : 4 entrées, deux couches cachées de 16 neurones (ReLU),
9 sorties Softmax. Optimiseur Adam, graine 42, 1 000 époques, gradient complet
(une mise à jour par époque sur tous les états).
Les deux acteurs sont initialisés avec exactement les mêmes poids, copiés
avant tout entraînement. Chaque acteur possède son propre optimiseur Adam.

- Partie 1 : entropie croisée, L1 = -log(p(a*)), avec Keras fit.
- Partie 2 : L2 = -somme_a p(a|s) Q(s,a), avec TensorFlow GradientTape.
  Les neuf valeurs Q ne sont pas des entrées ni des valeurs à prédire : elles
  servent uniquement à calculer la loss, sans modifier la Q-table.

Les deux pertes sont moyennées sur les 1294 états. Une mise à jour par époque,
1 000 époques par acteur.

### Évaluation

- Probabilité moyenne de choix optimal : pour chaque état, somme des probabilités
  Softmax des actions dont Q est maximale (ex aequo inclus), puis moyenne
  sur les 1294 états. Ce calcul est exact, sans bruit de tirage.
- Q-table : politique gloutonne (argmax Q), un épisode par départ.
- Acteurs 1 et 2 : tirage d'une action selon les neuf probabilités Softmax
  à chaque mouvement, y compris lors des revisites d'un état. 30 épisodes
  par départ et par acteur, soit 38 820 épisodes chacun. Même graine 2026
  et mêmes tirages uniformes par épisode et par pas pour les deux acteurs.
- Retour moyen par épisode : moyenne sur tous les épisodes de chaque politique.
  Les trois politiques utilisent les mêmes 1294 départs.
- Les récompenses réelles sont obtenues via l'environnement. Le retour est
  G = somme des gamma^t * r_t, avec gamma = 0.95 (paramètre de l'agent).
- Arrêt à la cible ou après 50 mouvements, sans arrêt anticipé des boucles.
- Coût moyen par épisode : nombre de mouvements si la cible est atteinte,
  51 en cas d'échec. Les trois politiques sont comparées sur les mêmes départs.
- Le taux de réussite est affiché en complément.

Les résultats portent sur les états utilisés pour l'apprentissage, et non
sur un test indépendant.

### Sorties

Dans `experiences/resultats_reseau/` :

1. `1_precision_entrainement.png` : probabilité moyenne de choix optimal des deux acteurs, ex aequo acceptés ;
2. `2_perte_entrainement.png` : entropie croisée de l'acteur 1 ;
3. `3_cout_moyen.png` : comparaison finale du coût moyen (à minimiser) ;
4. `4_retour_moyen.png` : comparaison finale du retour moyen actualisé (à maximiser) ;
5. `5_perte_acteur_q.png` : perte L2 de l'acteur 2 ;
6. `6_choix_optimaux_final.png` : comparaison finale des probabilités de choix optimal.

Les graphiques 3, 4 et 6 comparent la Q-table et les deux acteurs après
l'apprentissage, sans axe des époques. Les losses sont tracées séparément,
car leurs valeurs numériques ne sont pas directement comparables.

Modèles sauvegardés dans `experiences/modeles_reseau/` :
- `bras_trigo.keras` : acteur 1, entropie croisée ;
- `bras_trigo_q.keras` : acteur 2, valeur Q espérée.

L'animation historique ci-dessous reste probabiliste et utilise l'acteur 1.
L'évaluation finale des deux acteurs utilise désormais le tirage Softmax,
et non l'argmax demandé initialement dans la partie 1 du sujet. La Q-table
reste gloutonne comme référence. L'apprentissage des deux acteurs est inchangé.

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
