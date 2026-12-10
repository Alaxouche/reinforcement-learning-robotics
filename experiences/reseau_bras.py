"""Comparer deux acteurs : entropie croisee seule et avec penalite Q.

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


NB_EPOQUES_RESEAU = 500
GRAINE = 42
LAMBDA_Q = 0.5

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


def creer_reseau(loss):
    """Un reseau a quatre entrees et neuf probabilites en sortie."""
    keras.utils.set_random_seed(GRAINE)
    reseau = keras.Sequential([
        keras.Input(shape=(4,)),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(9, activation="softmax"),
    ])
    reseau.compile(optimizer=keras.optimizers.Adam(), loss=loss)
    return reseau


def cibles_penalite_q(q_etats):
    """Les neuf regrets Qmax - Q, non negatifs, calcules une seule fois."""
    return (np.max(q_etats, axis=1, keepdims=True) - q_etats).astype("float32")


@keras.saving.register_keras_serializable(package="robotique")
class EntropieCroiseePenaliteQ(keras.losses.Loss):
    """L = -log(p(a*)) + lambda_q * somme_a p(a) * (Qmax - Q(a))."""

    def __init__(self, lambda_q=0.5, reduction="sum_over_batch_size",
                 name="entropie_croisee_penalite_q", **kwargs):
        super().__init__(reduction=reduction, name=name, **kwargs)
        self.lambda_q = float(lambda_q)
        if not np.isfinite(self.lambda_q) or self.lambda_q < 0:
            raise ValueError("lambda_q doit etre fini et positif ou nul.")

    def call(self, y_true, p):
        # Cible : indice de l'action optimale, puis neuf regrets.
        actions = tf.cast(y_true[:, 0], tf.int64)
        regrets = tf.cast(y_true[:, 1:], p.dtype)
        ce = keras.losses.sparse_categorical_crossentropy(actions, p)
        penalite = tf.reduce_sum(p * regrets, axis=-1)
        return ce + self.lambda_q * penalite

    def get_config(self):
        return {**super().get_config(), "lambda_q": self.lambda_q}


def taux_choix_optimaux(q_etats, actions):
    """Accepte toutes les actions dont la valeur Q est maximale (ex aequo)."""
    valeurs = q_etats[np.arange(len(actions)), actions]
    return np.mean(valeurs == np.max(q_etats, axis=1))


def entropie_moyenne(p):
    """Entropie de Shannon moyenne en nats, sans modifier la politique."""
    return float(-np.mean(np.sum(p * np.log(np.clip(p, 1e-12, 1.0)), axis=1)))


class SuiviChoixOptimaux(keras.callbacks.Callback):
    """Gradient avant la mise a jour ; precision et entropie apres."""

    def __init__(self, X, q_etats, y, nom):
        super().__init__()
        self.X = tf.convert_to_tensor(X, dtype=tf.float32)
        self.y = tf.convert_to_tensor(y)
        self.nom = nom
        self.q_etats = q_etats
        self.taux = []
        self.normes = []
        self.entropies = []

    @tf.function
    def norme_gradient(self):
        # Meme loss moyenne que dans fit ; pas de mise a jour ici.
        with tf.GradientTape() as tape:
            p = self.model(self.X, training=True)
            loss = self.model.loss(self.y, p)
        gradients = tape.gradient(loss, self.model.trainable_variables)
        return tf.linalg.global_norm(gradients)

    def on_epoch_begin(self, epoch, logs=None):
        self.normes.append(float(self.norme_gradient().numpy()))

    def on_epoch_end(self, epoch, logs=None):
        p = np.asarray(self.model(self.X, training=False))
        actions = np.argmax(p, axis=1)
        self.taux.append(taux_choix_optimaux(self.q_etats, actions))
        self.entropies.append(entropie_moyenne(p))
        if (epoch + 1) % 100 == 0:
            print(f"{self.nom} | Epoque {epoch + 1}/{NB_EPOQUES_RESEAU} "
                  f"| Loss : {logs['loss']:.6f} "
                  f"| Choix optimaux : {100 * self.taux[-1]:.2f} %", flush=True)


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

    # 2. Meme architecture, memes poids initiaux, deux Adam independants.
    # Acteur 1 : une action cible ; acteur 2 : meme action + neuf regrets.
    regrets = cibles_penalite_q(q_etats)
    y_q = np.column_stack([y, regrets]).astype("float32")
    acteur1 = creer_reseau(keras.losses.SparseCategoricalCrossentropy())
    acteur2 = creer_reseau(EntropieCroiseePenaliteQ(lambda_q=LAMBDA_Q))
    acteur2.set_weights(acteur1.get_weights())

    print("Acteur 1 : entropie croisee avec cible dure", flush=True)
    suivi = SuiviChoixOptimaux(X, q_etats, y, "Acteur 1")
    history = acteur1.fit(
        X, y, epochs=NB_EPOQUES_RESEAU, batch_size=len(X),
        callbacks=[suivi], verbose=0,
    )

    print(f"Acteur 2 : entropie croisee + penalite Q, lambda={LAMBDA_Q}", flush=True)
    suivi2 = SuiviChoixOptimaux(X, q_etats, y_q, "Acteur 2")
    history2 = acteur2.fit(
        X, y_q, epochs=NB_EPOQUES_RESEAU, batch_size=len(X),
        callbacks=[suivi2], verbose=0,
    )

    # Les deux termes de la nouvelle loss sont positifs ou nuls.
    # Indicateurs Q communs aux deux acteurs, distincts des losses entrainees.
    q_max = np.max(q_etats, axis=1)
    borne_q = -float(np.mean(q_max))
    print("\nBorne theorique loss acteur 2 : 0")
    print(f"Borne valeur Q esperee negative : {borne_q:.6f}")
    for nom, reseau, traces in [
        ("Acteur 1", acteur1, suivi),
        ("Acteur 2", acteur2, suivi2),
    ]:
        p = np.asarray(reseau(X, training=False))
        actions = np.argmax(p, axis=1)
        q_choisies = q_etats[np.arange(len(actions)), actions]
        ecart_q = float(np.mean(q_max - q_choisies))
        perte_q = -float(np.mean(np.sum(p * q_etats, axis=1)))
        erreurs_confiantes = (q_choisies < q_max) & (p.max(axis=1) >= 0.95)
        print(f"{nom} | Ecart Q moyen glouton : {ecart_q:.6f} "
              f"| Valeur Q esperee negative : {perte_q:.6f} "
              f"| Entropie : {entropie_moyenne(p):.6f} nats "
              f"| Norme dernier gradient : {traces.normes[-1]:.6e} "
              f"| Erreurs a confiance >= 95 % : {erreurs_confiantes.sum()}/{len(p)}")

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

    # 4. Sauvegarder chaque acteur dans son propre fichier.
    DOSSIER_MODELES.mkdir(parents=True, exist_ok=True)
    acteur1.save(DOSSIER_MODELES / "bras_trigo.keras")
    acteur2.save(DOSSIER_MODELES / "bras_trigo_q_penalite.keras")
    DOSSIER_GRAPHIQUES.mkdir(parents=True, exist_ok=True)
    epoques = np.arange(1, NB_EPOQUES_RESEAU + 1)

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.plot(epoques, 100 * np.asarray(suivi.taux), label="Acteur 1 - Entropie croisee")
    ax.plot(epoques, 100 * np.asarray(suivi2.taux), label=f"Acteur 2 - CE + penalite Q (lambda={LAMBDA_Q})")
    ax.set(title="Taux de choix optimaux (ex aequo acceptes)",
           xlabel="Epoque", ylabel="Choix optimaux (%)", ylim=(0, 100))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(DOSSIER_GRAPHIQUES / "1_precision_entrainement.png", dpi=160)

    # Chaque loss est tracee separement : objectifs differents.
    for pertes, titre, ylabel, fichier in [
        (history.history["loss"], "Partie 1 - Entropie croisee",
         "Loss L1", "2_perte_entrainement.png"),
        (history2.history["loss"], f"Acteur 2 - CE + penalite Q (lambda={LAMBDA_Q})",
         "Loss L2", "5_perte_acteur_q.png"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        ax.plot(epoques, pertes, label="Loss")
        if fichier == "5_perte_acteur_q.png":
            ax.axhline(0, color="black", linestyle="--",
                       label="Borne theorique : 0")
            ax.legend()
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

    # 6. Diagnostics de convergence des deux acteurs.
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.plot(epoques, suivi.normes, label="Acteur 1")
    ax.plot(epoques, suivi2.normes, label="Acteur 2")
    ax.set_yscale("symlog", linthresh=1e-8)
    ax.set(title="Norme globale du gradient avant chaque mise a jour",
           xlabel="Epoque", ylabel="Norme L2 du gradient (echelle symlog)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(DOSSIER_GRAPHIQUES / "7_norme_gradients.png", dpi=160)

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.plot(epoques, suivi.entropies, label="Acteur 1")
    ax.plot(epoques, suivi2.entropies, label="Acteur 2")
    ax.axhline(np.log(q_etats.shape[1]), color="black", linestyle="--",
               label="Entropie uniforme maximale")
    ax.set(title="Entropie moyenne des sorties Softmax apres chaque mise a jour",
           xlabel="Epoque", ylabel="Entropie (nats)",
           ylim=(0, 1.05 * np.log(q_etats.shape[1])))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(DOSSIER_GRAPHIQUES / "8_entropie_softmax.png", dpi=160)

    print(f"\n8 graphiques enregistres dans : {DOSSIER_GRAPHIQUES}")
    plt.show()


if __name__ == "__main__":
    main()
