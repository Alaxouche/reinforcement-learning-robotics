"""Comparer trois objectifs d'apprentissage du meme acteur trigonometrique.

Tous les etats non terminaux sont utilises pour l'entrainement.
Evaluation des choix optimaux par argmax et du pilotage par tirage probabiliste.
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
TEMPERATURE_Q = 1.0
NB_REPETITIONS_EVAL = 30
GRAINE_EVAL = 12345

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


def cibles_probabilistes(q_etats, temperature=TEMPERATURE_Q):
    """Softmax stable des neuf valeurs Q, ligne par ligne."""
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("La temperature doit etre strictement positive.")
    z = (q_etats - np.max(q_etats, axis=1, keepdims=True)) / temperature
    poids = np.exp(z)
    return (poids / poids.sum(axis=1, keepdims=True)).astype("float32")


def taux_choix_optimaux(q_etats, actions):
    """Accepte toutes les actions dont la valeur Q est maximale (ex aequo)."""
    valeurs = q_etats[np.arange(len(actions)), actions]
    return np.mean(valeurs == np.max(q_etats, axis=1))


def entropie_moyenne(p):
    """Entropie de Shannon moyenne en nats, sans modifier la politique."""
    return float(-np.mean(np.sum(p * np.log(np.clip(p, 1e-12, 1.0)), axis=1)))


class SuiviChoixOptimaux(keras.callbacks.Callback):
    """Gradient avant la mise a jour ; precision et entropie apres."""

    def __init__(self, X, q_etats, y, nom="Acteur 1", cible_soft=False):
        super().__init__()
        self.X = tf.convert_to_tensor(X, dtype=tf.float32)
        self.y = tf.convert_to_tensor(y, dtype=tf.float32 if cible_soft else tf.int64)
        self.nom = nom
        self.cible_soft = cible_soft
        self.q_etats = q_etats
        self.taux = []
        self.normes = []
        self.entropies = []

    @tf.function
    def norme_gradient(self):
        # Meme entropie croisee moyenne que dans fit ; pas de mise a jour ici.
        with tf.GradientTape() as tape:
            p = self.model(self.X, training=True)
            if self.cible_soft:
                loss = tf.reduce_mean(keras.losses.categorical_crossentropy(self.y, p))
            else:
                loss = tf.reduce_mean(keras.losses.sparse_categorical_crossentropy(self.y, p))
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
    normes = []
    entropies = []

    for epoque in range(NB_EPOQUES_RESEAU):
        with tf.GradientTape() as tape:
            p = reseau(X_tf, training=True)
            loss_etats = -tf.reduce_sum(p * Q_tf, axis=1)
            loss = tf.reduce_mean(loss_etats)

        gradients = tape.gradient(loss, reseau.trainable_variables)
        normes.append(float(tf.linalg.global_norm(gradients).numpy()))
        optimiseur.apply_gradients(zip(gradients, reseau.trainable_variables))

        pertes.append(float(loss.numpy()))
        # Comme dans la partie 1, mesurer les choix apres la mise a jour.
        p_apres = np.asarray(reseau(X_tf, training=False))
        actions = np.argmax(p_apres, axis=1)
        taux.append(taux_choix_optimaux(q_etats, actions))
        entropies.append(entropie_moyenne(p_apres))
        if (epoque + 1) % 100 == 0:
            print(f"Acteur 2 | Epoque {epoque + 1}/{NB_EPOQUES_RESEAU} "
                  f"| Loss : {pertes[-1]:.6f} "
                  f"| Choix optimaux : {100 * taux[-1]:.2f} %", flush=True)

    return pertes, taux, normes, entropies


def evaluer_politique(env, departs, politique, gamma, max_pas, probabiliste=False):
    """Q-table : argmax ; acteur : nouveau tirage a chaque mouvement.

    Meme horizon et meme cout d'echec. Pas d'apprentissage durant le rejeu.
    Plusieurs episodes par depart pour estimer les moyennes stochastiques.
    """
    retours = []
    reussites = []
    couts = []
    repetitions = NB_REPETITIONS_EVAL if probabiliste else 1
    rng = np.random.default_rng(GRAINE_EVAL)
    if probabiliste:
        p = np.asarray(politique, dtype=np.float64)
        if p.shape != (env.nb_etats, env.nb_actions) or not np.isfinite(p).all() or np.any(p < 0) or np.any(p.sum(axis=1) <= 0):
            raise ValueError("Probabilites invalides.")
        p = p / p.sum(axis=1, keepdims=True)
        cumul = np.cumsum(p, axis=1)
        cumul[:, -1] = 1.0

    for depart in departs:
        for _ in range(repetitions):
            etat = env.reset(etat_depart=int(depart))
            G = 0.0
            facteur = 1.0
            termine = False
            for mouvement in range(1, max_pas + 1):
                if probabiliste:
                    action = int(np.searchsorted(cumul[etat], rng.random(), side="right"))
                else:
                    action = int(politique[etat])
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

    # 2. Trois acteurs independants, memes poids AVANT tout apprentissage.
    acteur1 = creer_reseau()
    acteur2 = creer_reseau(compiler=False)
    acteur3 = creer_reseau(compiler=False)
    poids_initiaux = acteur1.get_weights()
    acteur2.set_weights(poids_initiaux)
    acteur3.set_weights(poids_initiaux)
    acteur3.compile(optimizer="adam", loss="categorical_crossentropy")
    y_soft = cibles_probabilistes(q_etats)

    print("Partie 1 : apprentissage par entropie croisee", flush=True)
    suivi = SuiviChoixOptimaux(X, q_etats, y)
    history = acteur1.fit(
        X, y,
        epochs=NB_EPOQUES_RESEAU,
        batch_size=len(X),
        callbacks=[suivi],
        verbose=0,
    )

    print("Partie 2 : apprentissage par valeur Q esperee", flush=True)
    pertes2, taux2, normes2, entropies2 = entrainer_acteur_q(acteur2, X, q_etats)

    print(f"Acteur 3 : entropie croisee avec cible Softmax(Q/T), T={TEMPERATURE_Q}", flush=True)
    suivi3 = SuiviChoixOptimaux(X, q_etats, y_soft, nom="Acteur 3", cible_soft=True)
    history3 = acteur3.fit(
        X, y_soft,
        epochs=NB_EPOQUES_RESEAU,
        batch_size=len(X),
        callbacks=[suivi3],
        verbose=0,
    )
    borne_l3 = entropie_moyenne(y_soft)
    print(f"Borne theorique L3 (entropie des cibles) : {borne_l3:.6f}")

    # Borne inferieure de L2 pour une politique libre sur chaque etat.
    borne_l2 = -float(np.mean(np.max(q_etats, axis=1)))
    print(f"\nBorne theorique L2 : {borne_l2:.6f}")
    for nom, reseau, normes in [
        ("Acteur 1", acteur1, suivi.normes),
        ("Acteur 2", acteur2, normes2),
        ("Acteur 3", acteur3, suivi3.normes),
    ]:
        p = np.asarray(reseau(X, training=False))
        l2 = -float(np.mean(np.sum(p * q_etats, axis=1)))
        actions = np.argmax(p, axis=1)
        erreurs = q_etats[np.arange(len(actions)), actions] < q_etats.max(axis=1)
        erreurs_confiantes = erreurs & (p.max(axis=1) >= 0.95)
        print(f"{nom} | L2 finale : {l2:.6f} | Ecart a la borne : {l2 - borne_l2:.6f} "
              f"| Entropie : {entropie_moyenne(p):.6f} nats "
              f"| Norme dernier gradient : {normes[-1]:.6e} "
              f"| Erreurs a confiance >= 95 % : {erreurs_confiantes.sum()}/{len(p)}")

    # 3. Q-table gloutonne ; acteurs probabilistes (nouveau tirage a chaque pas).
    actions_q = np.argmax(q, axis=1)
    p1 = np.asarray(acteur1(X_tous, training=False))
    p2 = np.asarray(acteur2(X_tous, training=False))
    p3 = np.asarray(acteur3(X_tous, training=False))
    noms = ["Q-table", "Acteur 1", "Acteur 2", "Acteur 3"]
    politiques = [actions_q, p1, p2, p3]
    choix_optimaux = []
    retours_moyens = []
    couts_moyens = []
    masque_optimal = q_etats == q_etats.max(axis=1, keepdims=True)
    print(f"\nEvaluation : {len(departs)} departs | Q-table : 1 episode/depart "
          f"| Acteurs : {NB_REPETITIONS_EVAL} episodes/depart "
          f"| gamma = {agent.gamma} | max_pas = {agent.max_pas}")

    for indice, (nom, politique) in enumerate(zip(noms, politiques)):
        probabiliste = indice != 0
        # Argmax conserve uniquement comme diagnostic de classification.
        actions = np.argmax(politique, axis=1) if probabiliste else politique
        nb_optimaux = np.count_nonzero(masque_optimal[np.arange(len(departs)), actions[departs]])
        taux = 100 * nb_optimaux / len(departs)
        choix_optimaux.append(taux)
        if probabiliste:
            p_depart = politique[departs].astype(np.float64)
            p_depart /= p_depart.sum(axis=1, keepdims=True)
            taux_tirage = 100 * np.mean(np.sum(p_depart * masque_optimal, axis=1))
        else:
            taux_tirage = taux
        retours, reussites, couts = evaluer_politique(
            env, departs, politique, agent.gamma, agent.max_pas, probabiliste
        )
        retours_moyens.append(float(retours.mean()))
        couts_moyens.append(float(couts.mean()))
        print(f"{nom:8s} | Choix optimaux (argmax) : {taux:.2f} % "
              f"| Probabilite moyenne de tirer une action optimale : {taux_tirage:.2f} % "
              f"| Retour moyen : {retours.mean():.6f} "
              f"| Cout moyen : {couts.mean():.6f} "
              f"| Cibles atteintes : {reussites.sum()}/{len(reussites)} "
              f"({100 * reussites.mean():.2f} %)")

    # 4. Sauvegarder les trois acteurs dans des fichiers distincts.
    DOSSIER_MODELES.mkdir(parents=True, exist_ok=True)
    acteur1.save(DOSSIER_MODELES / "bras_trigo.keras")
    acteur2.save(DOSSIER_MODELES / "bras_trigo_q.keras")
    acteur3.save(DOSSIER_MODELES / "bras_trigo_q_soft.keras")
    DOSSIER_GRAPHIQUES.mkdir(parents=True, exist_ok=True)
    epoques = np.arange(1, NB_EPOQUES_RESEAU + 1)

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.plot(epoques, 100 * np.asarray(suivi.taux), label="Acteur 1 - Entropie croisee")
    ax.plot(epoques, 100 * np.asarray(taux2), label="Acteur 2 - Valeur Q esperee")
    ax.plot(epoques, 100 * np.asarray(suivi3.taux), label="Acteur 3 - Cible Softmax Q")
    ax.set(title="Taux de choix optimaux par argmax (ex aequo acceptes)",
           xlabel="Epoque", ylabel="Choix optimaux (%)", ylim=(0, 100))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(DOSSIER_GRAPHIQUES / "1_precision_entrainement.png", dpi=160)

    # Trois losses distinctes : leurs valeurs numeriques ne sont pas comparables.
    for pertes, titre, ylabel, fichier in [
        (history.history["loss"], "Partie 1 - Entropie croisee",
         "Loss L1", "2_perte_entrainement.png"),
        (pertes2, "Partie 2 - Valeur Q esperee negative",
         "Loss L2", "5_perte_acteur_q.png"),
        (history3.history["loss"], f"Acteur 3 - Entropie croisee Softmax Q (T={TEMPERATURE_Q})",
         "Loss L3", "9_perte_acteur_soft.png"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        ax.plot(epoques, pertes, label="Loss")
        if fichier == "5_perte_acteur_q.png":
            ax.axhline(borne_l2, color="black", linestyle="--",
                       label=f"Borne theorique : {borne_l2:.4f}")
            ax.legend()
        elif fichier == "9_perte_acteur_soft.png":
            ax.axhline(borne_l3, color="black", linestyle="--",
                       label=f"Entropie des cibles : {borne_l3:.4f}")
            ax.legend()
        ax.set(title=titre, xlabel="Epoque", ylabel=ylabel)
        ax.grid(alpha=0.3)
        fig.savefig(DOSSIER_GRAPHIQUES / fichier, dpi=160)

    # 5. Comparaisons finales apres apprentissage, sans axe des epoques.
    for valeurs, titre, ylabel, fichier in [
        (couts_moyens, "Cout moyen par episode (acteurs : tirage)",
         f"Cout moyen (echec = {agent.max_pas + 1})", "3_cout_moyen.png"),
        (retours_moyens, "Retour moyen par episode (acteurs : tirage)",
         "Retour moyen actualise", "4_retour_moyen.png"),
        (choix_optimaux, "Taux de choix optimaux final (argmax, diagnostic)",
         "Choix optimaux (%)", "6_choix_optimaux_final.png"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
        barres = ax.bar(noms, valeurs, color=["#3478c8", "#e78b28", "#329665", "#8959a8"], width=0.5)
        ax.bar_label(barres, fmt="%.3f", padding=4)
        ax.set(title=titre, ylabel=ylabel)
        ax.margins(y=0.15)
        ax.axhline(0, color="black", linewidth=0.7)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        fig.savefig(DOSSIER_GRAPHIQUES / fichier, dpi=160)

    # 6. Diagnostics de convergence des trois acteurs.
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.plot(epoques, suivi.normes, label="Acteur 1")
    ax.plot(epoques, normes2, label="Acteur 2")
    ax.plot(epoques, suivi3.normes, label="Acteur 3")
    ax.set_yscale("symlog", linthresh=1e-8)
    ax.set(title="Norme globale du gradient avant chaque mise a jour",
           xlabel="Epoque", ylabel="Norme L2 du gradient (echelle symlog)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(DOSSIER_GRAPHIQUES / "7_norme_gradients.png", dpi=160)

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.plot(epoques, suivi.entropies, label="Acteur 1")
    ax.plot(epoques, entropies2, label="Acteur 2")
    ax.plot(epoques, suivi3.entropies, label="Acteur 3")
    ax.axhline(np.log(q_etats.shape[1]), color="black", linestyle="--",
               label="Entropie uniforme maximale")
    ax.set(title="Entropie moyenne des sorties Softmax apres chaque mise a jour",
           xlabel="Epoque", ylabel="Entropie (nats)",
           ylim=(0, 1.05 * np.log(q_etats.shape[1])))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(DOSSIER_GRAPHIQUES / "8_entropie_softmax.png", dpi=160)

    print(f"\n9 graphiques enregistres dans : {DOSSIER_GRAPHIQUES}")
    plt.show()


if __name__ == "__main__":
    main()
