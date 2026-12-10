"""Comparer deux objectifs d'apprentissage du meme acteur trigonometrique.

Tous les etats non terminaux sont utilises pour l'entrainement.
Evaluation des actions optimales, du retour et du cout des politiques gloutonnes.
La Q-table est chargee sans etre modifiee ni recalculee.
"""

from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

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


def creer_reseau(compiler=True):
    """Un reseau a quatre entrees et neuf probabilites en sortie."""
    keras.utils.set_random_seed(GRAINE)
    reseau = keras.Sequential([
        keras.Input(shape=(4,)),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(9, activation="softmax"),
    ])
    if compiler:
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


def entrainer_acteur_q(reseau, X, q_etats):
    """Partie 2 : maximiser la valeur Q esperee, avec Q figee.

    Les entrees restent les quatre valeurs trigonometriques.
    Les neuf valeurs Q interviennent uniquement dans la loss.
    Une mise a jour Adam par epoque sur tous les etats.
    """
    X_tf = tf.convert_to_tensor(X, dtype=tf.float32)
    Q_tf = tf.convert_to_tensor(q_etats, dtype=tf.float32)
    optimiseur = keras.optimizers.Adam()
    pertes = []
    taux = []

    for epoque in range(NB_EPOQUES_RESEAU):
        with tf.GradientTape() as tape:
            p = reseau(X_tf, training=True)
            loss_etats = -tf.reduce_sum(p * Q_tf, axis=1)
            loss = tf.reduce_mean(loss_etats)

        gradients = tape.gradient(loss, reseau.trainable_variables)
        optimiseur.apply_gradients(zip(gradients, reseau.trainable_variables))

        pertes.append(float(loss.numpy()))
        # Comme dans la partie 1, mesurer les choix apres la mise a jour.
        p_apres = np.asarray(reseau(X_tf, training=False))
        actions = np.argmax(p_apres, axis=1)
        taux.append(taux_choix_optimaux(q_etats, actions))

    return pertes, taux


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

    # 2. Deux acteurs independants, memes poids AVANT tout apprentissage.
    acteur1 = creer_reseau()
    acteur2 = creer_reseau(compiler=False)
    acteur2.set_weights(acteur1.get_weights())

    print("Partie 1 : apprentissage par entropie croisee", flush=True)
    suivi = SuiviChoixOptimaux(X, q_etats)
    history = acteur1.fit(
        X, y,
        epochs=NB_EPOQUES_RESEAU,
        batch_size=len(X),
        callbacks=[suivi],
        verbose=0,
    )

    print("Partie 2 : apprentissage par valeur Q esperee", flush=True)
    pertes2, taux2 = entrainer_acteur_q(acteur2, X, q_etats)

    # 3. Politiques finales gloutonnes : aucune mise a jour ni tirage.
    actions_q = np.argmax(q, axis=1)
    actions1 = np.argmax(np.asarray(acteur1(X_tous, training=False)), axis=1)
    actions2 = np.argmax(np.asarray(acteur2(X_tous, training=False)), axis=1)
    noms = ["Q-table", "Acteur 1", "Acteur 2"]
    politiques = [actions_q, actions1, actions2]
    choix_optimaux = []
    retours_moyens = []
    couts_moyens = []
    print(f"\nEvaluation : {len(departs)} episodes par politique "
          f"| gamma = {agent.gamma} | max_pas = {agent.max_pas}")

    for nom, actions in zip(noms, politiques):
        nb_optimaux = np.count_nonzero(
            q[departs, actions[departs]] == q_etats.max(axis=1)
        )
        taux = 100 * nb_optimaux / len(departs)
        choix_optimaux.append(taux)
        retours, reussites, couts = evaluer_politique(
            env, departs, actions, agent.gamma, agent.max_pas
        )
        retours_moyens.append(float(retours.mean()))
        couts_moyens.append(float(couts.mean()))
        print(f"{nom:8s} | Choix optimaux : {nb_optimaux}/{len(departs)} "
              f"({taux:.2f} %) | Retour moyen : {retours.mean():.6f} "
              f"| Cout moyen : {couts.mean():.6f} "
              f"| Cibles atteintes : {reussites.sum()}/{len(departs)} "
              f"({100 * reussites.mean():.2f} %)")

    # 4. Sauvegarder les deux acteurs sans ecraser le modele de la partie 1.
    DOSSIER_MODELES.mkdir(parents=True, exist_ok=True)
    acteur1.save(DOSSIER_MODELES / "bras_trigo.keras")
    acteur2.save(DOSSIER_MODELES / "bras_trigo_q.keras")
    DOSSIER_GRAPHIQUES.mkdir(parents=True, exist_ok=True)
    epoques = np.arange(1, NB_EPOQUES_RESEAU + 1)

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.plot(epoques, 100 * np.asarray(suivi.taux), label="Acteur 1 - Entropie croisee")
    ax.plot(epoques, 100 * np.asarray(taux2), label="Acteur 2 - Valeur Q esperee")
    ax.set(title="Taux de choix optimaux (ex aequo acceptes)",
           xlabel="Epoque", ylabel="Choix optimaux (%)", ylim=(0, 100))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(DOSSIER_GRAPHIQUES / "1_precision_entrainement.png", dpi=160)

    # Deux losses distinctes : leurs valeurs numeriques ne sont pas comparables.
    for pertes, titre, ylabel, fichier in [
        (history.history["loss"], "Partie 1 - Entropie croisee",
         "Loss L1", "2_perte_entrainement.png"),
        (pertes2, "Partie 2 - Valeur Q esperee negative",
         "Loss L2", "5_perte_acteur_q.png"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        ax.plot(epoques, pertes)
        ax.set(title=titre, xlabel="Epoque", ylabel=ylabel)
        ax.grid(alpha=0.3)
        fig.savefig(DOSSIER_GRAPHIQUES / fichier, dpi=160)

    # 5. Comparaisons finales apres apprentissage, sans axe des epoques.
    for valeurs, titre, ylabel, fichier in [
        (couts_moyens, "Cout moyen par episode (a minimiser)",
         f"Cout moyen (echec = {agent.max_pas + 1})", "3_cout_moyen.png"),
        (retours_moyens, "Retour moyen par episode (a maximiser)",
         "Retour moyen actualise", "4_retour_moyen.png"),
        (choix_optimaux, "Taux de choix optimaux final",
         "Choix optimaux (%)", "6_choix_optimaux_final.png"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
        barres = ax.bar(noms, valeurs, color=["#3478c8", "#e78b28", "#329665"], width=0.5)
        ax.bar_label(barres, fmt="%.3f", padding=4)
        ax.set(title=titre, ylabel=ylabel)
        ax.margins(y=0.15)
        ax.axhline(0, color="black", linewidth=0.7)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        fig.savefig(DOSSIER_GRAPHIQUES / fichier, dpi=160)

    print(f"\n6 graphiques enregistres dans : {DOSSIER_GRAPHIQUES}")
    plt.show()


if __name__ == "__main__":
    main()
