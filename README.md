# Reinforcement Learning Robotics

## Parties 1 et 2 — Construire et comparer trois acteurs (avec variante entropique)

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
9 sorties Softmax. Optimiseur Adam, graine 42, 5 000 époques, gradient complet
(une mise à jour par époque sur tous les états).
Les trois acteurs sont initialisés avec exactement les mêmes poids, copiés
avant tout entraînement. Chaque acteur possède son propre optimiseur Adam.

- Partie 1 : entropie croisée, L1 = -log(p(a*)), avec Keras fit.
- Partie 2 : L2 = -somme_a p(a|s) Q(s,a), avec TensorFlow GradientTape.
  Les neuf valeurs Q ne sont pas des entrées ni des valeurs à prédire : elles
  servent uniquement à calculer la loss, sans modifier la Q-table.
- Variante expérimentale (acteur 3) : L3 = L2 - lambda * H(p),
  avec H(p) = -somme_a p(a|s) log(p(a|s)) et lambda = 0.5.
  Le terme entropique vise à limiter la saturation prématurée du Softmax.
  L'acteur 3 démarre des mêmes poids initiaux, pas des poids entraînés.
  Le coefficient LAMBDA_H est modifiable en tête du script.
  Cette variante est distincte de la partie 3 du sujet, consacrée au critique.

Les trois pertes sont moyennées sur les 1294 états. Une mise à jour par époque,
5 000 époques par acteur.

### Évaluation

- Taux de choix optimaux : l'action gloutonne du réseau est correcte si sa
  valeur Q est égale au maximum de la ligne, y compris en cas d'ex aequo.
- Retour moyen par épisode : un épisode par état initial non terminal, pour
  chacune des quatre politiques gloutonnes (argmax de Q ou de p).
- Les récompenses réelles sont obtenues via l'environnement. Le retour est
  G = somme des gamma^t * r_t, avec gamma = 0.95 (paramètre de l'agent).
- Arrêt à la cible ou après 50 mouvements, sans arrêt anticipé des boucles.
- Coût moyen par épisode : nombre de mouvements si la cible est atteinte,
  51 en cas d'échec. Les quatre politiques sont comparées sur les mêmes départs.
- Le taux de réussite est affiché en complément.

Les résultats portent sur les états utilisés pour l'apprentissage, et non
sur un test indépendant.

### Sorties

Dans `experiences/resultats_reseau/` :

1. `1_precision_entrainement.png` : taux de choix optimaux des trois acteurs, ex aequo acceptés ;
2. `2_perte_entrainement.png` : entropie croisée de l'acteur 1 ;
3. `3_cout_moyen.png` : comparaison finale du coût moyen (à minimiser) ;
4. `4_retour_moyen.png` : comparaison finale du retour moyen actualisé (à maximiser) ;
5. `5_perte_acteur_q.png` : perte L2 de l'acteur 2 et borne théorique ;
6. `6_choix_optimaux_final.png` : comparaison finale des choix optimaux ;
7. `7_norme_gradients.png` : norme globale L2 du gradient de chaque loss avant chaque mise à jour ;
8. `8_entropie_softmax.png` : entropie moyenne des probabilités Softmax après chaque mise à jour ;
9. `9_perte_acteur_entropie.png` : perte régularisée L3 et sa propre borne théorique.

Les graphiques 3, 4 et 6 comparent la Q-table et les trois acteurs après
l'apprentissage, sans axe des époques. Les losses sont tracées séparément,
car leurs valeurs numériques ne sont pas directement comparables.

La borne inférieure de L2 est calculée directement à partir de la Q-table :
L2_min = -moyenne_s max_a Q(s,a). Elle n'est pas nécessairement atteignable
par le réseau de capacité limitée. L'entropie moyenne est exprimée en nats
(0 pour une politique déterministe, log(9) pour une politique uniforme).
La faible entropie n'est pas en elle-même un signe d'erreur : le terminal
affiche également les choix non optimaux avec une confiance d'au moins 95 %,
la L2 non régularisée et la L3 finales des trois acteurs, leur écart à la borne L2 et leur dernière norme
de gradient. Les diagnostics ne modifient ni les losses ni les mises à jour.
Un bilan intermédiaire est affiché toutes les 500 époques.
La borne de L3 est -moyenne_s lambda * log(somme_a exp(Q(s,a)/lambda)),
calculée de façon stable. Les bornes supposent une politique libre par état.
Comparer les retours, coûts et choix optimaux, et non les valeurs brutes de losses différentes.

Modèles sauvegardés dans `experiences/modeles_reseau/` :
- `bras_trigo.keras` : acteur 1, entropie croisée ;
- `bras_trigo_q.keras` : acteur 2, valeur Q espérée ;
- `bras_trigo_q_entropie.keras` : acteur 3, valeur Q espérée régularisée.

L'animation historique ci-dessous reste probabiliste et utilise l'acteur 1 ;
l'évaluation finale des trois acteurs est exclusivement gloutonne.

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
