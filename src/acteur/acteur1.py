"""Acteur 1 : apprentissage supervise de la politique gloutonne d'une Q-table."""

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


def creer_reseau(nb_actions=9, graine=42, taux_apprentissage=0.001):
    """Reseau 4 -> 16 -> 16 -> nb_actions."""
    keras.utils.set_random_seed(graine)

    reseau = keras.Sequential([
        keras.Input(shape=(4,)),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(nb_actions, activation="softmax"),
    ], name="acteur1")

    reseau.compile(
        optimizer=keras.optimizers.Adam(learning_rate=taux_apprentissage),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return reseau


def apprendre(env, q_table, nb_epoques=1000, graine=42,
              taux_apprentissage=0.001, verbose=1):
    """Entraine le reseau sur tous les etats non terminaux et retourne
    le modele entraine ainsi que l'historique Keras (loss et accuracy).
    """
    q = np.asarray(q_table)
    forme = (env.nb_etats, env.nb_actions)
    if q.shape != forme or not np.isfinite(q).all():
        raise ValueError(f"Q-table invalide : forme attendue {forme}.")
    if nb_epoques <= 0:
        raise ValueError("Le nombre d'epoques doit etre positif.")

    # Donnees d'entree et etiquettes supervisees.
    etats = np.asarray(env.etats_depart, dtype=int)
    X = encoder_etats(env, etats)
    y = np.argmax(q[etats], axis=1)

    # Une mise a jour du gradient par epoque (batch complet).
    reseau = creer_reseau(env.nb_actions, graine, taux_apprentissage)
    historique = reseau.fit(
        X, y,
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
