"""Acteur 3 : maximisation de la valeur Q esperee sous la politique du reseau."""

import keras
import numpy as np


def encoder_etats(env, etats):
    """Quatre entrees : cos(theta1), sin(theta1), cos(theta2), sin(theta2)."""
    angles = np.asarray([env.angles(int(s)) for s in etats])
    theta1, theta2 = np.deg2rad(angles).T
    return np.column_stack([
        np.cos(theta1), np.sin(theta1),
        np.cos(theta2), np.sin(theta2),
    ]).astype(np.float32)


def loss_q(q, p):
    """Cout par etat : -somme_a p(a|s) * Q(s,a)."""
    return -keras.ops.sum(p * q, axis=-1)


def creer_reseau(nb_actions=9, graine=42, taux_apprentissage=0.001):
    """Reseau 4 -> 16 -> 16 -> nb_actions."""
    keras.utils.set_random_seed(graine)

    reseau = keras.Sequential([
        keras.Input(shape=(4,)),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(nb_actions, activation="softmax"),
    ], name="acteur3")

    reseau.compile(
        optimizer=keras.optimizers.Adam(learning_rate=taux_apprentissage),
        loss=loss_q,
        metrics=[keras.metrics.CategoricalAccuracy(name="accuracy")],
    )
    return reseau


def apprendre(env, q_table, nb_epoques=1000, graine=42,
              taux_apprentissage=0.001, verbose=1, poids_initiaux=None):
    """Entraine le reseau sur tous les etats non terminaux et retourne
    le modele entraine et l'historique (loss et accord argmax avec Q).
    """
    # Entrees trigonometriques et valeurs Q brutes utilisees dans la loss.
    etats = np.asarray(env.etats_depart, dtype=int)
    X = encoder_etats(env, etats)
    q = q_table[etats].astype(np.float32)

    # Une mise a jour du gradient par epoque (batch complet).
    reseau = creer_reseau(env.nb_actions, graine, taux_apprentissage)
    if poids_initiaux is not None:
        reseau.set_weights(poids_initiaux)
    historique = reseau.fit(
        X, q,
        epochs=nb_epoques,
        batch_size=len(X),
        verbose=verbose,
    )
    return reseau, historique


def probabilites(reseau, env, etat):
    """Probabilites des actions pour un etat."""
    X = encoder_etats(env, [etat])
    p = np.asarray(reseau(X, training=False)[0], dtype=np.float64)
    return p / p.sum()


def meilleure_action(reseau, env, etat):
    """Action de probabilite maximale."""
    return int(np.argmax(probabilites(reseau, env, etat)))


def choisir_action(reseau, env, etat, rng=None):
    """Tire une action selon la distribution Softmax."""
    if rng is None:
        rng = np.random.default_rng()
    p = probabilites(reseau, env, etat)
    return int(rng.choice(env.nb_actions, p=p))
