"""Comparer deux objectifs d'apprentissage du meme acteur trigonometrique.

Tous les etats non terminaux sont utilises pour l'entrainement.
Evaluation probabiliste des acteurs et comparaison avec la Q-table gloutonne.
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
REPETITIONS_EVALUATION = 30
GRAINE_EVALUATION = 2026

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


def normaliser_probabilites(p):
    """Corriger uniquement les erreurs d'arrondi des sorties Softmax."""
    p = np.asarray(p, dtype=np.float64)
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Probabilites invalides.")
    sommes = p.sum(axis=1, keepdims=True)
    if (sommes <= 0).any():
        raise ValueError("Distribution de probabilites vide.")
    return p / sommes


def taux_choix_optimaux(q_etats, p):
    """Probabilite moyenne de tirer une action optimale, ex aequo inclus."""
    p = normaliser_probabilites(p)
    optimales = q_etats == np.max(q_etats, axis=1, keepdims=True)
    return float(np.mean(np.sum(p * optimales, axis=1)))


class SuiviChoixOptimaux(keras.callbacks.Callback):
    """Mesure le taux de choix optimaux apres chaque mise a jour."""

    def __init__(self, X, q_etats):
        super().__init__()
        self.X = X
        self.q_etats = q_etats
        self.taux = []

    def on_epoch_end(self, epoch, logs=None):
        p = np.asarray(self.model(self.X, training=False))
        self.taux.append(taux_choix_optimaux(self.q_etats, p))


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
        taux.append(taux_choix_optimaux(q_etats, p_apres))

    return pertes, taux


def preparer_dynamique(env):
    """Precalculer la dynamique deterministe et les vraies recompenses."""
    transitions = np.zeros((env.nb_etats, env.nb_actions), dtype=int)
    recompenses = np.zeros_like(transitions, dtype=float)
    termines = np.zeros_like(transitions, dtype=bool)
    for etat in env.etats_depart:
        for action in env.actions_possibles(etat):
            env.reset(etat_depart=int(etat))
            suivant, r, termine = env.step(action)
            transitions[etat, action] = suivant
            recompenses[etat, action] = r
            termines[etat, action] = termine
    return transitions, recompenses, termines


def evaluer_politique(dynamique, departs, gamma, max_pas,
                     actions=None, probabilites=None, repetitions=1,
                     graine=GRAINE_EVALUATION):
    """Simuler les episodes en parallele, avec un nouveau tirage a chaque pas.

    Une politique fixe pour Q, ou un tirage Softmax pour un acteur.
    Cout = nombre de mouvements si succes, max_pas + 1 sinon.
    Les boucles ne sont pas arretees avant la limite.
    """
    if (actions is None) == (probabilites is None):
        raise ValueError("Donner une seule politique.")
    transitions, recompenses, termines = dynamique
    etats = np.repeat(departs, repetitions).astype(int)
    retours = np.zeros(len(etats), dtype=float)
    reussites = np.zeros(len(etats), dtype=bool)
    couts = np.full(len(etats), max_pas + 1, dtype=int)
    rng = np.random.default_rng(graine)
    if probabilites is not None:
        cumul = np.cumsum(normaliser_probabilites(probabilites), axis=1)
        cumul[:, -1] = 1.0

    facteur = 1.0
    for mouvement in range(1, max_pas + 1):
        actifs = np.flatnonzero(~reussites)
        if not len(actifs):
            break
        courants = etats[actifs]
        if probabilites is None:
            choix = actions[courants]
        else:
            # Memes nombres aleatoires par episode et par pas pour les deux acteurs.
            u = rng.random(len(etats))[actifs]
            choix = np.sum(u[:, None] >= cumul[courants], axis=1)
        retours[actifs] += facteur * recompenses[courants, choix]
        etats[actifs] = transitions[courants, choix]
        nouveaux_succes = actifs[termines[courants, choix]]
        reussites[nouveaux_succes] = True
        couts[nouveaux_succes] = mouvement
        facteur *= gamma
    return retours, reussites, couts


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

    # 3. Q-table gloutonne ; acteurs joues par tirage Softmax a chaque pas.
    actions_q = np.argmax(q, axis=1)
    p1 = normaliser_probabilites(acteur1(X_tous, training=False))
    p2 = normaliser_probabilites(acteur2(X_tous, training=False))
    noms = ["Q-table", "Acteur 1", "Acteur 2"]
    politiques = [
        dict(actions=actions_q),
        dict(probabilites=p1, repetitions=REPETITIONS_EVALUATION),
        dict(probabilites=p2, repetitions=REPETITIONS_EVALUATION),
    ]
    choix_optimaux = [
        100.0,
        100 * taux_choix_optimaux(q_etats, p1[departs]),
        100 * taux_choix_optimaux(q_etats, p2[departs]),
    ]
    retours_moyens = []
    couts_moyens = []
    dynamique = preparer_dynamique(env)
    print(f"\nEvaluation : {len(departs)} departs communs "
          f"| gamma = {agent.gamma} | max_pas = {agent.max_pas}")
    print(f"Q-table : 1 episode/depart ; acteurs : "
          f"{REPETITIONS_EVALUATION} episodes/depart (tirage Softmax).")

    for nom, politique, taux in zip(noms, politiques, choix_optimaux):
        retours, reussites, couts = evaluer_politique(
            dynamique, departs, agent.gamma, agent.max_pas, **politique
        )
        retours_moyens.append(float(retours.mean()))
        couts_moyens.append(float(couts.mean()))
        print(f"{nom:8s} | Probabilite moyenne de choix optimal : {taux:.2f} % "
              f"| Retour moyen : {retours.mean():.6f} "
              f"| Cout moyen : {couts.mean():.6f} "
              f"| Cibles atteintes : {reussites.sum()}/{len(reussites)} "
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
    ax.set(title="Probabilite moyenne de choix optimal (ex aequo acceptes)",
           xlabel="Epoque", ylabel="Probabilite (%)", ylim=(0, 100))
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
        (choix_optimaux, "Probabilite moyenne de choix optimal (finale)",
         "Probabilite (%)", "6_choix_optimaux_final.png"),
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
