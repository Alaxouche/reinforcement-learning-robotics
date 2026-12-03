"""Apprentissage supervise de la Q-table : un seul reseau trigonometrique.

80 % des etats pour l'entrainement, 20 % pour la validation.
La Q-table est chargee sans etre modifiee ni recalculee.
"""

import csv
from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np

from experiences.animation_bras import creer_agent
from experiences.evaluer_reseau import couts_q, couts_reseau, statistiques
from experiences.suivi_apprentissage import preparer_transitions


NB_EPOQUES_RESEAU = 400
INTERVALLE_PILOTAGE = 10
REPETITIONS_PILOTAGE = 30
GRAINE_PILOTAGE = 2026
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


class SuiviPilotage(keras.callbacks.Callback):
    """Evaluer la politique probabiliste sans modifier le reseau."""

    def __init__(self, env, q, departs, idx_train, idx_val, max_pas):
        super().__init__()
        self.departs = departs
        self.cibles = env.etats_objectif
        self.max_pas = max_pas
        self.transitions = np.asarray(preparer_transitions(env), dtype=int)
        self.X = transformer_angles(
            np.asarray([env.angles(s) for s in range(env.nb_etats)])
        )
        self.groupes = {
            "Entraînement": idx_train,
            "Validation": idx_val,
            "Global": np.arange(len(departs)),
        }
        couts = couts_q(departs, self.transitions, self.cibles, max_pas, q)
        self.reference = {
            nom: statistiques(couts[idx], max_pas)
            for nom, idx in self.groupes.items()
        }
        self.mesures = []

    def mesurer(self, epoque):
        # Prediction de tous les etats : une trajectoire peut traverser les
        # deux ensembles. La repartition concerne uniquement le depart.
        p = np.asarray(self.model(self.X, training=False), dtype=float)
        if p.shape != self.transitions.shape or not np.isfinite(p).all() or (p < 0).any():
            raise ValueError("Probabilites du reseau invalides.")
        sommes = p.sum(axis=1, keepdims=True)
        if (sommes <= 0).any():
            raise ValueError("Probabilites du reseau nulles.")
        p /= sommes
        # Memes tirages uniformes par trajectoire et par pas a chaque mesure.
        couts = couts_reseau(
            self.departs, self.transitions, self.cibles, self.max_pas, p,
            REPETITIONS_PILOTAGE, np.random.default_rng(GRAINE_PILOTAGE)
        )
        stats = {nom: statistiques(couts[idx], self.max_pas)
                 for nom, idx in self.groupes.items()}
        self.mesures.append((epoque, stats))
        print(f"Pilotage {epoque:>3}/{NB_EPOQUES_RESEAU} | "
              f"train : cout {stats['Entraînement'][3]:.3f}, "
              f"{stats['Entraînement'][2]:.2f} % | "
              f"val : cout {stats['Validation'][3]:.3f}, "
              f"{stats['Validation'][2]:.2f} %", flush=True)

    def on_train_begin(self, logs=None):
        self.mesurer(0)

    def on_epoch_end(self, epoch, logs=None):
        numero = epoch + 1
        if numero % INTERVALLE_PILOTAGE == 0 or numero == NB_EPOQUES_RESEAU:
            self.mesurer(numero)

    def sauvegarder(self):
        """Deux courbes et les resultats numeriques de chaque evaluation."""
        chemin = DOSSIER_GRAPHIQUES / "evolution_pilotage.csv"
        with chemin.open("w", newline="", encoding="utf-8-sig") as fichier:
            writer = csv.writer(fichier, delimiter=";")
            writer.writerow(["epoque", "ensemble", "politique", "etats_initiaux",
                             "reussites", "trajectoires", "taux_reussite_pct",
                             "cout_moyen_penalise"])
            for epoque, stats in self.mesures:
                for nom, idx in self.groupes.items():
                    for politique, valeurs in [
                        ("Q-table", self.reference[nom]), ("Reseau", stats[nom])
                    ]:
                        n, total, taux, cout = valeurs
                        writer.writerow([epoque, nom, politique, len(idx), n,
                                         total, f"{taux:.6f}", f"{cout:.6f}"])

        epoques = [epoque for epoque, _ in self.mesures]
        for indice, titre, ylabel, nom_fichier, maximum in [
            (3, "Evolution du coût moyen du pilotage",
             f"Coût moyen (échec = {self.max_pas + 1})",
             "3_evolution_cout.png", self.max_pas + 1),
            (2, "Evolution du taux de réussite du pilotage",
             "Cible atteinte (%)", "4_evolution_reussite.png", 100),
        ]:
            fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
            for nom, couleur, style in [
                ("Entraînement", "#3478c8", "-"),
                ("Validation", "#e78b28", "--"),
            ]:
                ax.plot(epoques, [stats[nom][indice] for _, stats in self.mesures],
                        label=f"Réseau - {nom.lower()}", color=couleur,
                        linestyle=style, marker=".", markersize=4)
            ref = self.reference["Global"][indice]
            ax.axhline(ref, color="#16803c", linestyle=":",
                       label=f"Q-table (global) : {ref:.3f}")
            ax.set(title=titre, xlabel="Epoque", ylabel=ylabel,
                   xlim=(0, NB_EPOQUES_RESEAU), ylim=(0, maximum * 1.04))
            ax.grid(alpha=0.3)
            ax.legend()
            fig.savefig(DOSSIER_GRAPHIQUES / nom_fichier, dpi=160)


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
    suivi = SuiviPilotage(env, q, departs, idx_train, idx_val, agent.max_pas)
    history = reseau.fit(
        X[idx_train], y[idx_train],
        validation_data=(X[idx_val], y[idx_val]),
        epochs=NB_EPOQUES_RESEAU,
        batch_size=len(idx_train),
        validation_batch_size=len(idx_val),
        callbacks=[suivi],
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

    # 4. Courbes d'apprentissage et de pilotage.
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

    suivi.sauvegarder()
    print(f"4 graphiques et CSV enregistres dans : {DOSSIER_GRAPHIQUES}")
    plt.show()


if __name__ == "__main__":
    main()
