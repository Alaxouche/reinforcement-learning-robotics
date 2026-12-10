"""Apprentissage supervise de la Q-table : un seul reseau trigonometrique.

Tous les etats non terminaux sont utilises pour l'entrainement.
Evaluation des actions optimales, du retour et du cout des politiques gloutonnes.
La Q-table est chargee sans etre modifiee ni recalculee.
"""

from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np

from experiences.animation_bras import creer_agent


NB_EPOQUES_RESEAU = 1000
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
                   loss="sparse_categorical_crossentropy")
    return reseau


def taux_choix_optimaux(q_etats, actions):
    """Accepte toutes les actions dont la valeur Q est maximale (ex aequo)."""
    valeurs = q_etats[np.arange(len(actions)), actions]
    return np.mean(valeurs == np.max(q_etats, axis=1))


class SuiviChoixOptimaux(keras.callbacks.Callback):
    """Mesure le taux de choix optimaux apres chaque mise a jour."""

    def __init__(self, X, q_etats):
        super().__init__()
        self.X = X
        self.q_etats = q_etats
        self.taux = []

    def on_epoch_end(self, epoch, logs=None):
        p = np.asarray(self.model(self.X, training=False))
        actions = np.argmax(p, axis=1)
        self.taux.append(taux_choix_optimaux(self.q_etats, actions))


def evaluer_politique(env, departs, actions, gamma, max_pas):
    """Un episode glouton par depart, sans apprentissage ni exploration.

    G = r_0 + gamma*r_1 + ... ; les recompenses viennent de env.step.
    Cout = nombre de mouvements si succes, max_pas + 1 sinon.
    Un echec est joue jusqu'a max_pas, meme en cas de boucle.
    """
    retours = []
    reussites = []
    couts = []
    for depart in departs:
        etat = env.reset(etat_depart=int(depart))
        G = 0.0
        facteur = 1.0
        termine = False
        for mouvement in range(1, max_pas + 1):
            action = int(actions[etat])
            etat, recompense, termine = env.step(action)
            G += facteur * recompense
            facteur *= gamma
            if termine:
                break
        retours.append(G)
        reussites.append(termine)
        couts.append(mouvement if termine else max_pas + 1)
    return np.asarray(retours), np.asarray(reussites), np.asarray(couts)


def main():
    # 1. Charger la Q-table figee et tous les etats non terminaux.
    if not CHEMIN_Q.is_file():
        raise FileNotFoundError(f"Q-table introuvable : {CHEMIN_Q}")
    agent = creer_agent(mode="distance", nb_actions=9, entrainer=False)
    env = agent.env
    q = np.load(CHEMIN_Q, allow_pickle=False)
    if q.shape != agent.Q.shape or not np.isfinite(q).all():
        raise ValueError(f"Q-table invalide : forme attendue {agent.Q.shape}.")
    q.setflags(write=False)

    departs = np.asarray(env.etats_depart, dtype=int)
    angles = np.asarray([env.angles(s) for s in range(env.nb_etats)])
    X_tous = transformer_angles(angles)
    X = X_tous[departs]
    q_etats = q[departs]
    # Une action optimale par etat pour l'entropie croisee.
    y = np.argmax(q_etats, axis=1)
    print(f"Entrainement sur {len(departs)} etats non terminaux")

    # 2. Entrainement de l'acteur : une mise a jour par epoque.
    reseau = creer_reseau()
    suivi = SuiviChoixOptimaux(X, q_etats)
    history = reseau.fit(
        X, y,
        epochs=NB_EPOQUES_RESEAU,
        batch_size=len(X),
        callbacks=[suivi],
        verbose=0,
    )

    # 3. Evaluation finale des actions, en acceptant les ex aequo.
    p = np.asarray(reseau(X_tous, training=False))
    actions_reseau = np.argmax(p, axis=1)
    actions_q = np.argmax(q, axis=1)
    taux = taux_choix_optimaux(q_etats, actions_reseau[departs])
    nb_optimaux = np.count_nonzero(
        q[departs, actions_reseau[departs]] == q_etats.max(axis=1)
    )
    print(f"Choix optimaux du reseau : {nb_optimaux}/{len(departs)} "
          f"({100 * taux:.2f} %)")

    # 4. Comparer les retours et les couts des deux politiques gloutonnes.
    # Memes etats initiaux, meme environnement et meme duree maximale.
    print(f"\nEvaluation : {len(departs)} episodes par politique "
          f"| gamma = {agent.gamma} | max_pas = {agent.max_pas}")
    noms = ["Q-table", "Reseau"]
    retours_moyens = []
    couts_moyens = []
    for nom, actions in zip(noms, [actions_q, actions_reseau]):
        retours, reussites, couts = evaluer_politique(
            env, departs, actions, agent.gamma, agent.max_pas
        )
        retours_moyens.append(float(retours.mean()))
        couts_moyens.append(float(couts.mean()))
        print(f"{nom:8s} | Retour moyen : {retours.mean():.6f} "
              f"| Cout moyen : {couts.mean():.6f} "
              f"| Cibles atteintes : {reussites.sum()}/{len(departs)} "
              f"({100 * reussites.mean():.2f} %)")

    # 5. Sauvegarder l'acteur et les deux courbes d'apprentissage.
    DOSSIER_MODELES.mkdir(parents=True, exist_ok=True)
    reseau.save(DOSSIER_MODELES / "bras_trigo.keras")
    DOSSIER_GRAPHIQUES.mkdir(parents=True, exist_ok=True)
    epoques = np.arange(1, NB_EPOQUES_RESEAU + 1)

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.plot(epoques, 100 * np.asarray(suivi.taux))
    ax.set(title="Taux de choix optimaux du reseau (ex aequo acceptes)",
           xlabel="Epoque", ylabel="Choix optimaux (%)", ylim=(0, 100))
    ax.grid(alpha=0.3)
    fig.savefig(DOSSIER_GRAPHIQUES / "1_precision_entrainement.png", dpi=160)

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.plot(epoques, history.history["loss"])
    ax.set(title="Perte du reseau trigonometrique",
           xlabel="Epoque", ylabel="Entropie croisee")
    ax.grid(alpha=0.3)
    fig.savefig(DOSSIER_GRAPHIQUES / "2_perte_entrainement.png", dpi=160)

    # 6. Comparaison finale : deux indicateurs, sans axe des epoques.
    for valeurs, titre, ylabel, fichier in [
        (couts_moyens, "Cout moyen par episode (a minimiser)",
         "Nombre moyen de mouvements (echec = 51)", "3_cout_moyen.png"),
        (retours_moyens, "Retour moyen par episode (a maximiser)",
         "Retour moyen actualise", "4_retour_moyen.png"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
        barres = ax.bar(noms, valeurs, color=["#3478c8", "#e78b28"], width=0.5)
        ax.bar_label(barres, fmt="%.3f", padding=4)
        ax.set(title=titre, ylabel=ylabel)
        ax.margins(y=0.15)
        ax.axhline(0, color="black", linewidth=0.7)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        fig.savefig(DOSSIER_GRAPHIQUES / fichier, dpi=160)

    print(f"\n4 graphiques enregistres dans : {DOSSIER_GRAPHIQUES}")
    plt.show()


if __name__ == "__main__":
    main()
