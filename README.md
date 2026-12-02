# Reinforcement Learning Robotics

## Étude : imiter la meilleure Q-table avec deux réseaux Keras

La Q-table de référence est dans `experiences/q_tables/meilleure_q_9.npy`.
**Le script du réseau la charge et ne la réentraîne ni ne la modifie.**
Si elle est absente, le programme affiche une erreur plutôt que de lancer
50 nouveaux Q-learning. La Q-table doit rester sauvegardée sur GitHub.

Lancement à la racine du dépôt :

    py -m pip install -r requirements.txt
    py -m experiences.reseau_bras

### Protocole expérimental

**1. Données supervisées.** On prend les 1294 états non terminaux de notre
bras, chacun représenté par un couple d'angles. Pour chaque état, la
réponse attendue est `argmax(Q[s])` dans la Q-table sauvegardée.
On ne cherche pas à prédire les neuf valeurs de Q.

**2. Entraîner deux réseaux sur les mêmes exemples.**

- `angles` : deux entrées (theta1, theta2), normalisées par 360 dans
  une couche Keras ;
- `trigo` : quatre entrées (cos(theta1), sin(theta1),
  cos(theta2), sin(theta2)).

Les réseaux ont deux couches cachées de 64 neurones, neuf sorties
softmax, et sont entraînés pendant 1000 époques avec des batchs de 64.

**Entraînement / validation.** Les 1294 états sont mélangés (graine 42)
puis séparés : 1035 états (80 %) pour l'entraînement, 259 états (20 %)
pour la validation. Les mêmes ensembles servent aux deux réseaux.
Les états de validation ne servent jamais à ajuster les poids : Keras
mesure seulement leur perte et leur précision à la fin de chaque époque
(`validation_data`). Si l'entraînement progresse mais pas la validation,
le réseau apprend par cœur (surapprentissage).

**Modèle final.** La validation sert uniquement de test. Pour recopier
la Q-table, il ne faut perdre aucune case : chaque réseau est donc
réentraîné de zéro sur les 1294 états, avec les mêmes réglages. Ce
modèle final pilote le bras et il est sauvegardé en `.keras`.

**3. Tester deux façons de choisir une action pour chaque réseau.**

- `argmax` : prendre l'indice de la plus grande probabilité softmax ;
  évaluation déterministe sur tous les 1294 départs ;
- `tirage` : choisir aléatoirement une action selon les neuf probabilités
  softmax de l'état courant, renouveler le tirage à chaque pas ;
  refaire l'expérience sur tous les départs 30 fois.

On stoppe chaque trajectoire quand le bras atteint la cible. Après
50 mouvements sans réussite, le coût retenu est 51.

Cela donne **quatre méthodes évaluées, mais seulement deux réseaux
entraînés**. Pour les quatre, on mesure le taux de réussite et le
nombre moyen de mouvements. On compare à la Q-table d'origine.

### Quatre graphiques automatiques

En lançant le script, quatre fenêtres Matplotlib sont produites,
et quatre PNG sont enregistrés dans `experiences/resultats_reseau/` :

1. `1_precision_entrainement.png` : précision d'imitation de Q
   en fonction des époques, entraînement (trait plein) et
   validation (pointillés) ;
2. `2_perte_entrainement.png` : perte d'entraînement et de
   validation en fonction des époques ;
3. `3_taux_reussite.png` : taux de réussite des quatre méthodes
   et ligne de référence de la Q-table ;
4. `4_cout_moyen.png` : coût moyen pénalisé des quatre méthodes
   et ligne de référence de la Q-table.

Pour le tirage, la barre d'erreur du graphe 4 représente **l'écart-type
des 30 moyennes par répétition**, pas un intervalle de confiance.

### Interprétation

La métrique principale pour les trajets est le **coût moyen pénalisé**.
Le taux de réussite est indispensable pour savoir si un bon coût moyen
cache des échecs. La précision d'entraînement mesure seulement si le
réseau imite les actions recommandées par la Q-table.

Le code affiche automatiquement le meilleur réseau **observé sur cette
exécution** et la différence de coût avec la Q-table. On ne peut pas
affirmer d'avance qu'une méthode sera toujours meilleure.

Limite scientifique : les trajectoires utilisent les modèles finaux,
qui ont vu les 1294 états. Elles mesurent la qualité du pilotage sur la
grille. La généralisation se lit sur la précision et la perte de
validation (phase 80/20). Les résultats d'un seul
entraînement des réseaux ne suffisent pas à établir une supériorité
statistique générale.

### Paramètres modifiables

Dans `experiences/reseau_bras.py` :

    NB_EPOQUES_RESEAU = 1000
    TAILLE_BATCH = 64
    PART_VALIDATION = 0.2
    NB_REPETITIONS = 30
    THETA1, THETA2 = 180, 90

Les deux modèles sont aussi sauvegardés dans
`experiences/modeles_reseau/bras_angles.keras` et
`experiences/modeles_reseau/bras_trigo.keras`.

## Q-learning historique

    py -m experiences.suivi_apprentissage
    py -m experiences.animation_bras


## Animation des trajectoires : Q-table contre les deux reseaux

Une animation affiche **cinq bras cote a cote**, tous depuis **la meme position initiale** :

1. Q-table de reference (argmax Q) ;
2. reseau angles + argmax ;
3. reseau angles + tirage selon les 9 probabilites ;
4. reseau trigo + argmax ;
5. reseau trigo + tirage selon les 9 probabilites.

La trace du bout du bras reste visible. Chaque panneau indique le nombre
de mouvements et si la cible est atteinte ou si la trajectoire echoue.
Les trajectoires sont limitees a 50 mouvements ; une boucle avec argmax
est signalee des qu'elle est detectee (cout d'echec = 51).
Les tirages sont renouveles a chaque mouvement ; `--seed` permet de
reproduire exactement les memes tirages.

Pour lancer l'animation depuis la racine du depot :

    py -m experiences.comparer_trajectoires

Pour choisir les angles de depart (multiples de 10 degres) :

    py -m experiences.comparer_trajectoires --theta1 120 --theta2 70

Pour un depart aleatoire reproductible :

    py -m experiences.comparer_trajectoires --aleatoire --seed 10

Pour sauvegarder le resultat en GIF :

    py -m experiences.comparer_trajectoires --gif

Pour enregistrer uniquement le GIF sans ouvrir de fenetre :

    py -m experiences.comparer_trajectoires --gif --sans-affichage

Le GIF est cree dans
`experiences/animations/comparaison_trajectoires.gif` (non ajoute a Git).
Les deux modeles `.keras` doivent d'abord exister sur le PC :
ils sont generes par `py -m experiences.reseau_bras`.
**Le script d'animation ne lance aucun entrainement : il lit seulement
les modeles existants et la Q-table de reference, sans modifier ces fichiers.**
