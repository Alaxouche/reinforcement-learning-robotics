"""Graphiques et comparaison des trois acteurs.

Depuis la racine du depot : py -m experiences.graphes_acteurs
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiences.animation_bras import creer_agent
from src.acteur import acteur1, acteur2, acteur3


NB_EPOQUES = 1000
GRAINE = 42
NB_REPETITIONS = 30
GRAINE_EVAL = 12345

DOSSIER = Path(__file__).resolve().parent
CHEMIN_Q = DOSSIER / "q_tables" / "meilleure_q_9.npy"
DOSSIER_GRAPHES = DOSSIER / "graphes_acteurs"

NOMS = ["Q-table", "Acteur 1", "Acteur 2", "Acteur 3"]
COULEURS = ["#3478c8", "#e78b28", "#329665", "#8959a8"]


def enregistrer(fig, nom):
    fig.savefig(DOSSIER_GRAPHES / nom, dpi=180, bbox_inches="tight")


def tracer_courbes(historiques, q, departs):
    """Les losses ont des significations differentes : trois figures distinctes."""
    epoques = np.arange(1, NB_EPOQUES + 1)

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, historique in enumerate(historiques, start=1):
        ax.plot(epoques, 100 * np.asarray(historique["accuracy"]),
                label=NOMS[i], color=COULEURS[i])
    ax.set(title="Accord avec argmax Q pendant l'apprentissage",
           xlabel="Epoque", ylabel="Accuracy (%)", ylim=(0, 100))
    ax.grid(alpha=0.3)
    ax.legend()
    enregistrer(fig, "01_accuracy.png")

    # Minimum theorique si les distributions de chaque etat sont libres.
    q_depart = q[departs]
    e = np.exp(q_depart - q_depart.max(axis=1, keepdims=True))
    cibles = e / e.sum(axis=1, keepdims=True)
    entropie = -np.mean(np.sum(cibles * np.log(np.maximum(cibles, 1e-300)), axis=1))
    bornes = [0.0, entropie, -q_depart.max(axis=1).mean()]
    titres = ["Cross-entropy (cible argmax)",
              "Cross-entropy (cible Softmax de Q)",
              "Valeur Q esperee negative"]

    for i, historique in enumerate(historiques, start=1):
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(epoques, historique["loss"], color=COULEURS[i], label="Loss")
        ax.axhline(bornes[i - 1], linestyle="--", color="gray",
                   label=f"Borne theorique : {bornes[i - 1]:.4f}")
        ax.set(title=f"Acteur {i} - {titres[i - 1]}",
               xlabel="Epoque", ylabel="Loss")
        ax.grid(alpha=0.3)
        ax.legend()
        enregistrer(fig, f"0{i+1}_loss_acteur{i}.png")


def preparer_dynamique(env):
    """Memorise les vraies transitions et recompenses de l'environnement."""
    transitions = np.zeros((env.nb_etats, env.nb_actions), dtype=int)
    recompenses = np.zeros_like(transitions, dtype=float)
    terminaux = np.zeros(env.nb_etats, dtype=bool)
    terminaux[list(env.etats_objectif)] = True
    for s in env.etats_depart:
        for a in range(env.nb_actions):
            env.reset(etat_depart=int(s))
            suivant, r, _ = env.step(a)
            transitions[s, a] = suivant
            recompenses[s, a] = r
    return transitions, recompenses, terminaux


def evaluer(p, departs, dynamique, gamma, max_pas, repetitions):
    """Tire une nouvelle action a chaque pas, avec arret a la cible."""
    transitions, recompenses, terminaux = dynamique
    rng = np.random.default_rng(GRAINE_EVAL)
    etats = np.repeat(departs, repetitions)
    actifs = np.ones(len(etats), dtype=bool)
    couts = np.full(len(etats), max_pas + 1, dtype=int)
    retours = np.zeros(len(etats))

    cumul = np.cumsum(p, axis=1)
    cumul[:, -1] = 1.0

    for k in range(1, max_pas + 1):
        indices = np.flatnonzero(actifs)
        if not len(indices):
            break
        s = etats[indices]
        u = rng.random(len(etats))[indices]
        actions = np.sum(u[:, None] >= cumul[s], axis=1)
        retours[indices] += gamma ** (k - 1) * recompenses[s, actions]
        suivants = transitions[s, actions]
        etats[indices] = suivants
        finis = indices[terminaux[suivants]]
        couts[finis] = k
        actifs[finis] = False

    return 100 * np.mean(~actifs), couts.mean(), retours.mean()


def tracer_barres(valeurs, titre, ylabel, nom, pourcentage=False):
    fig, ax = plt.subplots(figsize=(8, 5))
    barres = ax.bar(NOMS, valeurs, color=COULEURS, width=0.6)
    ax.bar_label(barres, fmt="%.2f", padding=4)
    ax.set(title=titre, ylabel=ylabel)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    if pourcentage:
        ax.set_ylim(0, 112)
    else:
        ax.margins(y=0.15)
    enregistrer(fig, nom)


def main():
    DOSSIER_GRAPHES.mkdir(parents=True, exist_ok=True)
    agent = creer_agent(mode="distance", nb_actions=9, charger_q=CHEMIN_Q,
                        entrainer=False)
    env, q = agent.env, agent.Q
    departs = np.asarray(env.etats_depart)
    X = acteur1.encoder_etats(env, range(env.nb_etats))

    historiques = []
    # La Q-table sert de reference gloutonne, sans exploration.
    p_q = np.eye(env.nb_actions)[np.argmax(q, axis=1)]
    politiques = [p_q]

    for i, acteur in enumerate([acteur1, acteur2, acteur3], start=1):
        print(f"\n--- Entrainement acteur {i} ---", flush=True)
        reseau, historique = acteur.apprendre(
            env, q, nb_epoques=NB_EPOQUES, graine=GRAINE, verbose=0
        )
        historiques.append(historique.history)
        p = np.asarray(reseau(X, training=False), dtype=np.float64)
        politiques.append(p / p.sum(axis=1, keepdims=True))
        print(f"Loss finale : {historique.history['loss'][-1]:.6f}")

    tracer_courbes(historiques, q, departs)
    dynamique = preparer_dynamique(env)
    optimales = q[departs] == q[departs].max(axis=1, keepdims=True)
    accord, proba_opt, reussites, couts, retours = [], [], [], [], []

    print("\n--- Evaluation finale (tirage pour les acteurs) ---")
    for i, (nom, p) in enumerate(zip(NOMS, politiques)):
        p_depart = p[departs]
        actions = p_depart.argmax(axis=1)
        accord.append(100 * optimales[np.arange(len(departs)), actions].mean())
        proba_opt.append(100 * np.sum(p_depart * optimales, axis=1).mean())
        taux, cout, retour = evaluer(
            p, departs, dynamique, agent.gamma, agent.max_pas,
            1 if i == 0 else NB_REPETITIONS
        )
        reussites.append(taux)
        couts.append(cout)
        retours.append(retour)
        print(f"{nom:8s} | Argmax optimal : {accord[-1]:.2f}% "
              f"| P(action optimale) : {proba_opt[-1]:.2f}% "
              f"| Reussite : {taux:.2f}% | Cout : {cout:.3f} "
              f"| Retour : {retour:.3f}")

    tracer_barres(accord, "Actions optimales par argmax (ex aequo acceptes)",
                  "Actions optimales (%)", "05_argmax_optimal.png", True)
    tracer_barres(proba_opt, "Probabilite de tirer une action optimale",
                  "Probabilite moyenne (%)", "06_probabilite_optimale.png", True)
    tracer_barres(reussites, "Taux de reussite des trajectoires",
                  "Reussite (%)", "07_reussite.png", True)
    tracer_barres(couts, "Cout moyen par trajectoire (echec = 51)",
                  "Mouvements / cout penalise", "08_cout_moyen.png")
    tracer_barres(retours, "Retour actualise moyen par trajectoire",
                  "Retour moyen", "09_retour_moyen.png")
    print(f"\nGraphiques enregistres dans {DOSSIER_GRAPHES}")
    plt.show()


if __name__ == "__main__":
    main()
