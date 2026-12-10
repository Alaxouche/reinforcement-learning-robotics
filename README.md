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
- Acteur 2 : cible probabiliste q = softmax(Q[s]/T), avec T = 0.5,
  entropie croisée L2 = -somme_a q(a|s) log(p(a|s)).
  La température TEMPERATURE_Q est modifiable en tête du script (T > 0).
  Les neuf valeurs Q participent à la construction des cibles, et non aux
  entrées du réseau.

Les deux acteurs utilisent Keras fit. La méthode 2 est une variante
expérimentale, distincte de la loss originale du professeur -somme p Q.
L'ancienne loss et la variante avec régularisation entropique ne sont plus
entraînées. Le critique n'est pas encore implémenté.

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
5. `5_perte_acteur_q.png` : entropie croisée de l'acteur 2 et borne théorique H(q) ;
6. `6_choix_optimaux_final.png` : choix optimaux finaux ;
7. `7_norme_gradients.png` : normes des gradients des deux losses ;
8. `8_entropie_softmax.png` : entropies moyennes des sorties.

Les pertes ne sont pas directement comparables : la cible dure et la cible
probabiliste sont différentes. La borne inférieure de l'entropie croisée
de l'acteur 2 est l'entropie moyenne des cibles H(q). Le réseau de capacité
limitée n'atteint pas nécessairement cette borne.

Modèles sauvegardés dans `experiences/modeles_reseau/` :
- `bras_trigo.keras` : acteur 1 ;
- `bras_trigo_q_soft.keras` : acteur 2.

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
