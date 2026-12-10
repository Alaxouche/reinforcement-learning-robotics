# Reinforcement Learning Robotics

## Comparaison de deux acteurs

La Q-table de référence est dans `experiences/q_tables/meilleure_q_9.npy`.
Elle est chargée sans être modifiée ni relancer le Q-learning.

Depuis la racine du dépôt :

    py -m pip install -r requirements.txt
    py -m experiences.reseau_bras

### Apprentissage

Les 1294 états non terminaux sont utilisés pour l'apprentissage.
Chaque état est représenté par quatre entrées : cos(theta1), sin(theta1),
cos(theta2), sin(theta2).

Architecture commune : 4 entrées, deux couches de 16 neurones ReLU,
9 sorties Softmax. Même initialisation, graine 42, Adam indépendant pour
chaque acteur, 500 époques et une mise à jour par époque sur tous les états.

- Acteur 1 : cible dure, action optimale argmax(Q[s]), entropie croisée
  L1 = -log(p(a*)).
- Acteur 2 : même cible dure et pénalité Q, avec D(s,a) = max_b Q(s,b) - Q(s,a).
  L2 = -log(p(a*)) + lambda * somme_a p(a|s) D(s,a).
  Le coefficient LAMBDA_Q est fixé à 0.5 et modifiable en tête du script.
  Les neuf regrets sont utilisés uniquement dans la loss, jamais en entrée
  du réseau. La loss personnalisée est enregistrée auprès de Keras.

Les deux acteurs utilisent Keras fit. La méthode 2 est une variante
expérimentale de la loss originale du professeur -somme p Q, à laquelle
on ajoute l'entropie croisée (à une constante et une pondération près).
Les variantes précédentes ne sont plus entraînées. Le critique n'est pas
encore implémenté.

### Évaluation

- Taux de choix optimaux : action gloutonne de valeur Q maximale, ex aequo inclus.
- Un épisode par état initial non terminal, pour chacune des trois politiques
  gloutonnes (Q-table, acteur 1, acteur 2), avec les mêmes départs.
- Retour actualisé G = somme des gamma^t * r_t, gamma = 0.95.
- Arrêt à la cible ou après 50 mouvements ; coût de 51 en cas d'échec.
- Coût moyen, retour moyen et taux de réussite affichés dans le terminal.
- Écart Q glouton moyen : moyenne de max_a Q(s,a) - Q(s,argmax(p)).
  Le terminal affiche aussi la valeur Q espérée négative, l'entropie,
  la norme du dernier gradient et les erreurs à confiance >= 95 %.

Les résultats portent sur les états d'apprentissage, pas sur un test indépendant.

### Sorties

Dans `experiences/resultats_reseau/` :

1. `1_precision_entrainement.png` : taux de choix optimaux des deux acteurs ;
2. `2_perte_entrainement.png` : entropie croisée de l'acteur 1 ;
3. `3_cout_moyen.png` : coût moyen final ;
4. `4_retour_moyen.png` : retour moyen final ;
5. `5_perte_acteur_q.png` : entropie croisée + pénalité Q de l'acteur 2 et borne théorique 0 ;
6. `6_choix_optimaux_final.png` : choix optimaux finaux ;
7. `7_norme_gradients.png` : normes des gradients des deux losses ;
8. `8_entropie_softmax.png` : entropies moyennes des sorties.

Les pertes ne sont pas directement comparables : l'acteur 2 possède un
terme supplémentaire non négatif. La borne inférieure des deux losses est 0,
mais le réseau de capacité limitée ne l'atteint pas nécessairement.

Modèles sauvegardés dans `experiences/modeles_reseau/` :
- `bras_trigo.keras` : acteur 1 ;
- `bras_trigo_q_penalite.keras` : acteur 2.

Les anciens fichiers générés localement ne sont pas supprimés automatiquement.
Le bilan intermédiaire est affiché toutes les 100 époques.
L'animation historique utilise l'acteur 1 et reste probabiliste.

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
