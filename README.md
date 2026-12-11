# Reinforcement Learning Robotics

## Comparaison de trois acteurs — imitation, valeur Q et coût des trajectoires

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

- Acteur 3 : deux phases, 800 époques d'imitation (même entropie croisée
  que l'acteur 1), puis 200 époques d'optimisation directe du coût attendu
  des trajectoires. La seconde phase conserve les poids et biais appris,
  initialise un nouvel Adam (taux 0,0003) et utilise GradientTape.
  Les transitions déterministes f(s,a) sont obtenues via l'environnement.
  Pour un état non terminal, C_0(s)=1 et C_h(s)=1+somme_a p(a|s) C_{h-1}(f(s,a)).
  Pour un état terminal, C_h(s)=0 pour tout h.
  La loss est la moyenne des C_50(s) sur les 1294 départs : un succès en k
  mouvements coûte k, un échec coûte 51. TensorFlow différencie toute la
  récurrence ; aucun tirage ni valeur Q n'est nécessaire dans cette phase.
  Le réseau reste trigonométrique et la Q-table n'est pas nécessaire au pilotage.
  Cette variante expérimentale ne constitue pas le critique demandé dans le sujet.

Une mise à jour par époque, 1 000 époques par acteur. Les 800 premières
époques de l'acteur 3 et les 200 dernières sont configurables via
NB_EPOQUES_IMITATION et NB_EPOQUES_RESEAU.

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
9. `9_perte_acteur_trajectoires.png` : entropie croisée de la phase 1 et coût attendu de la phase 2, sur deux axes distincts. Le coût est mesuré avant puis après chaque mise à jour de la seconde phase.

Les graphiques 3, 4 et 6 comparent la Q-table et les trois acteurs après
l'apprentissage, sans axe des époques. Les losses sont tracées séparément,
car leurs valeurs numériques ne sont pas directement comparables.

La borne inférieure de L2 est calculée directement à partir de la Q-table :
L2_min = -moyenne_s max_a Q(s,a). Elle n'est pas nécessairement atteignable
par le réseau de capacité limitée. L'entropie moyenne est exprimée en nats
(0 pour une politique déterministe, log(9) pour une politique uniforme).
La ligne verticale à 800 époques marque le changement d'objectif de l'acteur 3 sur les graphiques 1, 7 et 8. Les normes de gradient des pertes différentes ne sont pas directement comparables. La faible entropie n'est pas en elle-même un signe d'erreur : le terminal
affiche également les choix non optimaux avec une confiance d'au moins 95 %,
la L2 finale des trois acteurs, leur écart à la borne et leur dernière norme
de gradient. Les diagnostics ne modifient ni les losses ni les mises à jour.
Un bilan intermédiaire est affiché toutes les 100 époques.

Modèles sauvegardés dans `experiences/modeles_reseau/` :
- `bras_trigo.keras` : acteur 1, entropie croisée ;
- `bras_trigo_q.keras` : acteur 2, valeur Q espérée ;
- `bras_trigo_trajectoires.keras` : acteur 3, imitation puis optimisation des trajectoires.

Les anciens fichiers locaux `bras_trigo_q_soft.keras` et `9_perte_acteur_soft.png`
ne sont plus produits ni utilisés ; ils peuvent rester sur le disque après un ancien essai.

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
