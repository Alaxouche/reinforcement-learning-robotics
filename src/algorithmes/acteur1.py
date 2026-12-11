"""Acteur 1 : apprentissage supervise de la politique gloutonne d'une Q-table."""

import keras
import numpy as np


class Acteur1:
    """Reseau trigonometrique, entraine par entropie croisee."""

    def __init__(self, environnement, graine=42, taux_apprentissage=0.001):
        self.env = environnement
        self.rng = np.random.default_rng(graine)
        keras.utils.set_random_seed(graine)

        self.reseau = keras.Sequential([
            keras.Input(shape=(4,)),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(self.env.nb_actions, activation="softmax"),
        ], name="acteur1")

        self.reseau.compile(
            optimizer=keras.optimizers.Adam(learning_rate=taux_apprentissage),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

    def encoder_etats(self, etats):
        """Encode chaque etat en cos(theta1), sin(theta1), cos(theta2), sin(theta2)."""
        angles = np.asarray([self.env.angles(int(s)) for s in etats])
        theta1, theta2 = np.deg2rad(angles).T
        return np.column_stack([
            np.cos(theta1), np.sin(theta1),
            np.cos(theta2), np.sin(theta2),
        ]).astype(np.float32)

    def apprendre(self, q_table, nb_epoques=1000, verbose=1):
        """Imite argmax Q sur tous les etats non terminaux, sans modifier Q."""
        q = np.asarray(q_table)
        forme = (self.env.nb_etats, self.env.nb_actions)
        if q.shape != forme or not np.isfinite(q).all():
            raise ValueError(f"Q-table invalide : forme attendue {forme}.")
        if nb_epoques <= 0:
            raise ValueError("Le nombre d'epoques doit etre positif.")

        etats = np.asarray(self.env.etats_depart, dtype=int)
        X = self.encoder_etats(etats)
        y = np.argmax(q[etats], axis=1)

        # Une mise a jour du gradient par epoque (batch complet).
        return self.reseau.fit(
            X, y,
            epochs=nb_epoques,
            batch_size=len(X),
            verbose=verbose,
        )

    def probabilites(self, etat):
        """Probabilites des actions pour un etat."""
        X = self.encoder_etats([etat])
        p = np.asarray(self.reseau(X, training=False)[0], dtype=np.float64)
        return p / p.sum()

    def meilleure_action(self, etat):
        """Action de probabilite maximale."""
        return int(np.argmax(self.probabilites(etat)))

    def choisir_action(self, etat):
        """Tirage d'une action selon la distribution Softmax."""
        return int(self.rng.choice(self.env.nb_actions, p=self.probabilites(etat)))
