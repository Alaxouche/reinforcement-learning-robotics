# Reinforcement Learning Robotics

Projet d'apprentissage par renforcement utilisant le Q-learning tabulaire.

## Installation

Depuis la racine du dépôt :

    py -m pip install -r requirements.txt

## Q-learning du bras robotique

Pour suivre l'apprentissage :

    py -m experiences.suivi_apprentissage

Pour animer le bras avec le menu interactif :

    py -m experiences.animation_bras

La Q-table de référence à neuf actions est conservée dans `experiences/q_tables/meilleure_q_9.npy`.
Pour l'utiliser directement sans réentraîner l'agent :

    py -m experiences.animation_bras --charger-q experiences/q_tables/meilleure_q_9.npy
