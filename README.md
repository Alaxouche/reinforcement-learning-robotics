# Reinforcement Learning Robotics

## Comparaison de trois acteurs — deux méthodes originales et cibles Softmax Q

La Q-table de référence est dans `experiences/q_tables/meilleure_q_9.npy`.
Elle est chargée sans être modifiée ni relancer le Q-learning.

Depuis la racine du dépôt :

    py -m pip install -r requirements.txt
    py -m experiences.reseau_bras

### Apprentissage des acteurs

Les 1294 états non terminaux du bras constituent tous les exemples d'apprentissage.
Chaque état est représenté par quatre entrées : cos(theta1), sin(theta1),
cos(theta2), sin(theta2). L'étiquette dure de l'acteur 1 est une action optimale choisie par
`argmax(Q[s])`.

Architecture : 4 entrées, deux couches cachées de 16 neurones (ReLU),
9 sorties Softmax. Optimiseur Adam, graine 42, 1 000 époques, gradient complet
(une mise à jour par époque sur tous les états).
Les trois acteurs sont initialisés avec exactement les mêmes poids, copiés
avant tout entraînement. Chaque acteur possède son propre optimiseur Adam.

- Partie 1 : entropie croisée, L1 = -log(p(a*)), avec Keras fit.
- Partie 2 : L2 = -somme_a p(a|s) Q(s,a), avec TensorFlow GradientTape.
  Les neuf valeurs Q ne sont pas des entrées ni des valeurs à prédire : elles
  servent uniquement à calculer la loss, sans modifier la Q-table.

- Acteur 3 : cible probabiliste q(s,a) = softmax(Q(s,.) / T)[a],
  avec T = 1.0 (TEMPERATURE_Q), et L3 = -somme_a q(s,a) log(p(a|s)).
  Keras fit avec categorical_crossentropy. Les entrées restent les angles ;
  la Q-table sert à construire la cible et n'est pas nécessaire au pilotage.
  Cette méthode est distincte de la partie 3 du sujet consacrée au critique.

Les trois pertes sont moyennées sur les 1294 états. Une mise à jour par époque,
1 000 époques par acteur.

### Évaluation

- Taux de choix optimaux : diagnostic de classification par argmax, ex aequo acceptés.
  Le terminal affiche aussi la probabilité moyenne de tirer une action optimale.
- Pilotage : la Q-table choisit argmax(Q) ; les trois acteurs tirent une nouvelle
  action selon leurs neuf probabilités à chaque mouvement, même en revisitant un état.
- Retour moyen par épisode : un épisode par départ pour la Q-table et 30 épisodes
  par départ pour chaque acteur (38 820 épisodes par acteur). Le nombre de répétitions
  NB_REPETITIONS_EVAL et la graine GRAINE_EVAL sont modifiables dans le script.
  Les trois acteurs utilisent la même graine d'évaluation.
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

1. `1_precision_entrainement.png` : taux de choix optimaux des trois acteurs par argmax, ex aequo acceptés ;
2. `2_perte_entrainement.png` : entropie croisée de l'acteur 1 ;
3. `3_cout_moyen.png` : comparaison finale du coût moyen (à minimiser) ;
4. `4_retour_moyen.png` : comparaison finale du retour moyen actualisé (à maximiser) ;
5. `5_perte_acteur_q.png` : perte L2 de l'acteur 2 et borne théorique ;
6. `6_choix_optimaux_final.png` : comparaison finale des choix optimaux par argmax (diagnostic) ;
7. `7_norme_gradients.png` : norme globale L2 du gradient de chaque loss avant chaque mise à jour ;
8. `8_entropie_softmax.png` : entropie moyenne des probabilités Softmax après chaque mise à jour ;
9. `9_perte_acteur_soft.png` : entropie croisée de l'acteur 3 et borne théorique H(q).

Les graphiques 3, 4 et 6 comparent la Q-table et les trois acteurs après
l'apprentissage, sans axe des époques. Les losses sont tracées séparément,
car leurs valeurs numériques ne sont pas directement comparables.

La borne inférieure de L2 est calculée directement à partir de la Q-table :
L2_min = -moyenne_s max_a Q(s,a). Elle n'est pas nécessairement atteignable
par le réseau de capacité limitée. L'entropie moyenne est exprimée en nats
(0 pour une politique déterministe, log(9) pour une politique uniforme).
La borne de L3 est l'entropie moyenne des cibles Softmax Q, pour une politique libre. La faible entropie n'est pas en elle-même un signe d'erreur : le terminal
affiche également les choix non optimaux avec une confiance d'au moins 95 %,
la L2 finale des trois acteurs, leur écart à la borne et leur dernière norme
de gradient. Les diagnostics ne modifient ni les losses ni les mises à jour.
Un bilan intermédiaire est affiché toutes les 100 époques.

Modèles sauvegardés dans `experiences/modeles_reseau/` :
- `bras_trigo.keras` : acteur 1, entropie croisée ;
- `bras_trigo_q.keras` : acteur 2, valeur Q espérée ;
- `bras_trigo_q_soft.keras` : acteur 3, imitation de la distribution Softmax Q.

L'animation historique ci-dessous reste probabiliste et utilise l'acteur 1 ;
l'évaluation finale du pilotage des trois acteurs est également probabiliste.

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
