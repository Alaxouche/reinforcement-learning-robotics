"""Apprentissage supervise de la Q-table : un seul reseau trigonometrique.

80 % des etats pour l'entrainement, 20 % pour la validation.
La Q-table est chargee sans etre modifiee ni recalculee.
"""

from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np

from experiences.animation_bras import creer_agent


NB_EPOQUES_RESEAU = 2550
PART_VALIDATION = 0.2
GRAINE = 42

DOSSIER = Path(__file__).resolve().parent
CHEMIN_Q = DOSSIER / "q_tables" / "meilleure_q_9.npy"
DOSSIER_MODELES = DOSSIER / "modeles_reseau"
DOSSIER_GRAPHIQUES = DOSSIER / "resultats_reseau"


def transformer_angles(angles):
    """Quatre entrees : cos(theta1), sin(theta1), cos(theta2), sin(theta2)."""
    radians = np.deg2rad(angles)
    return np.column_stack([
        np.cos(radians[:, 0]), np.sin(radians[:, 0]),
        np.cos(radians[:, 1]), np.sin(radians[:, 1]),
    ]).astype("float32")


def creer_reseau():
    """Un reseau a quatre entrees et neuf probabilites en sortie."""
    keras.utils.set_random_seed(GRAINE)
    reseau = keras.Sequential([
        keras.Input(shape=(4,)),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(9, activation="softmax"),
    ])
    reseau.compile(optimizer="adam",
                   loss="sparse_categorical_crossentropy",
                   metrics=["accuracy"])
    return reseau


def main():
    # 1. Charger la Q-table et les etats non terminaux.
    if not CHEMIN_Q.is_file():
        raise FileNotFoundError(f"Q-table introuvable : {CHEMIN_Q}")
    agent = creer_agent(mode="distance", nb_actions=9, entrainer=False)
    env = agent.env
    q = np.load(CHEMIN_Q, allow_pickle=False)
    if q.shape != agent.Q.shape or not np.isfinite(q).all():
        raise ValueError(f"Q-table invalide : forme attendue {agent.Q.shape}.")

    departs = np.asarray(env.etats_depart, dtype=int)
    angles = np.asarray([env.angles(s) for s in departs], dtype="float32")
    X = transformer_angles(angles)
    # Etiquette : indice de la meilleure action selon la Q-table.
    y = np.argmax(q[departs], axis=1)

    # 2. Separation reproductible, sans chevauchement.
    melange = np.random.default_rng(GRAINE).permutation(len(departs))
    nb_validation = int(round(PART_VALIDATION * len(departs)))
    idx_val = np.sort(melange[:nb_validation])
    idx_train = np.sort(melange[nb_validation:])
    print(f"Exemples : {len(idx_train)} entrainement | "
          f"{len(idx_val)} validation")

    # 3. Gradient sur tous les etats d'entrainement : une mise a jour par epoque.
    # La validation ne modifie pas les poids.
    reseau = creer_reseau()
    history = reseau.fit(
        X[idx_train], y[idx_train],
        validation_data=(X[idx_val], y[idx_val]),
        epochs=NB_EPOQUES_RESEAU,
        batch_size=len(idx_train),
        validation_batch_size=len(idx_val),
        verbose=0,
    )
    h = history.history

    _, accuracy_train = reseau.evaluate(X[idx_train], y[idx_train], batch_size=len(idx_train), verbose=0)
    _, accuracy_val = reseau.evaluate(X[idx_val], y[idx_val], batch_size=len(idx_val), verbose=0)
    meilleure_epoque = int(np.argmin(h["val_loss"])) + 1
    print(f"Precision entrainement : {100 * accuracy_train:.2f} %")
    print(f"Precision validation : {100 * accuracy_val:.2f} %")
    print(f"Perte de validation minimale a l'epoque {meilleure_epoque}")

    # Sauvegarder exactement le reseau entraine sur les 80 %.
    DOSSIER_MODELES.mkdir(parents=True, exist_ok=True)
    reseau.save(DOSSIER_MODELES / "bras_trigo.keras")

    # 4. Seuls les deux graphiques d'apprentissage sont conserves.
    DOSSIER_GRAPHIQUES.mkdir(parents=True, exist_ok=True)
    epoques = np.arange(1, len(h["loss"]) + 1)

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.plot(epoques, np.asarray(h["accuracy"]) * 100, label="Entrainement")
    ax.plot(epoques, np.asarray(h["val_accuracy"]) * 100,
            linestyle="--", label="Validation")
    ax.set(title="Precision du reseau trigonometrique",
           xlabel="Epoque", ylabel="Actions predites correctement (%)",
           ylim=(0, 100))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(DOSSIER_GRAPHIQUES / "1_precision_entrainement.png", dpi=160)

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.plot(epoques, h["loss"], label="Entrainement")
    ax.plot(epoques, h["val_loss"], linestyle="--", label="Validation")
    ax.set(title="Perte du reseau trigonometrique",
           xlabel="Epoque", ylabel="Entropie croisee")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(DOSSIER_GRAPHIQUES / "2_perte_entrainement.png", dpi=160)

    print(f"2 graphiques enregistres dans : {DOSSIER_GRAPHIQUES}")
    plt.show()


if __name__ == "__main__":
    main()
