"""Comparer les performances de pilotage Q-table / reseau (tirage softmax).

Lancer apres l'entrainement a 400 epoques :
    py -m experiences.evaluer_reseau

Aucun apprentissage ni modification des poids ou de la Q-table.
Les groupes sont definis par les ETATS INITIAUX, pas par les etats traverses.
"""

import argparse
import csv

import matplotlib.pyplot as plt
import numpy as np

from experiences.animation_bras import creer_agent
from experiences.comparer_trajectoires import charger_probabilites, trajectoire
from experiences.suivi_apprentissage import preparer_transitions


def couts_q(departs, transitions, cibles, max_pas, q):
    """Une trajectoire par depart : la politique Q est deterministe."""
    actions = np.argmax(q, axis=1)
    couts = []
    for depart in departs:
        _, mouvements, resultat = trajectoire(
            depart, transitions, cibles, max_pas, actions=actions
        )
        couts.append(len(mouvements) if resultat == "reussite" else max_pas + 1)
    return np.asarray(couts)


def couts_reseau(departs, transitions, cibles, max_pas, p, repetitions, rng):
    """Simuler les trajectoires en parallele, avec un tirage a chaque pas."""
    transitions = np.asarray(transitions, dtype=int)
    cibles = np.asarray(list(cibles), dtype=int)
    etats = np.repeat(departs, repetitions)
    couts = np.full(etats.size, max_pas + 1, dtype=int)
    couts[np.isin(etats, cibles)] = 0
    # Une ligne par etat, une colonne par action.
    cumul = np.cumsum(p, axis=1)
    cumul[:, -1] = 1.0

    for pas in range(1, max_pas + 1):
        actifs = np.flatnonzero(couts == max_pas + 1)
        if actifs.size == 0:
            break
        courants = etats[actifs]
        # Memes nombres aleatoires par trajectoire et par pas a chaque evaluation.
        u = rng.random(etats.size)[actifs]
        actions = np.sum(u[:, None] >= cumul[courants], axis=1)
        suivants = transitions[courants, actions]
        etats[actifs] = suivants
        atteints = np.isin(suivants, cibles)
        couts[actifs[atteints]] = pas

    return couts.reshape(len(departs), repetitions)


def statistiques(couts, max_pas):
    succes = int(np.count_nonzero(couts <= max_pas))
    total = int(couts.size)
    return succes, total, 100 * succes / total, float(couts.mean())


def graphique(resultats, indice, titre, ylabel, fichier, ymax, unite=""):
    """Barres groupees : memes ensembles de departs pour les deux politiques."""
    from experiences.reseau_bras import DOSSIER_GRAPHIQUES

    x = np.arange(len(resultats))
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    largeur = 0.34
    for j, (nom, couleur) in enumerate(
            [("Q-table (argmax)", "#3478c8"), ("Réseau (tirage)", "#0d9488")]):
        valeurs = [ligne[j + 1][indice] for ligne in resultats]
        barres = ax.bar(x + (j - 0.5) * largeur, valeurs, largeur,
                       label=nom, color=couleur)
        ax.bar_label(barres, labels=[f"{v:.2f}{unite}" for v in valeurs],
                     padding=4, fontsize=10)
    ax.set_xticks(x, [ligne[0] for ligne in resultats])
    ax.set(title=titre, ylabel=ylabel, ylim=(0, ymax))
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    fig.savefig(DOSSIER_GRAPHIQUES / fichier, dpi=160)


def main():
    from experiences.reseau_bras import (
        CHEMIN_Q, DOSSIER_GRAPHIQUES, GRAINE, PART_VALIDATION,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--sans-affichage", action="store_true")
    args = parser.parse_args()
    if args.repetitions <= 0:
        parser.error("--repetitions doit etre strictement positif")
    if args.seed < 0:
        parser.error("--seed doit etre positif ou nul")

    agent = creer_agent(mode="distance", nb_actions=9, entrainer=False)
    env = agent.env
    q = np.load(CHEMIN_Q, allow_pickle=False)
    if q.shape != agent.Q.shape or not np.isfinite(q).all():
        raise ValueError(f"Q-table invalide : forme attendue {agent.Q.shape}.")
    transitions = preparer_transitions(env)
    p = charger_probabilites(env)
    departs = np.asarray(env.etats_depart, dtype=int)

    # Reproduire exactement le partage de experiences.reseau_bras.
    melange = np.random.default_rng(GRAINE).permutation(len(departs))
    nb_validation = int(round(PART_VALIDATION * len(departs)))
    idx_val = np.sort(melange[:nb_validation])
    idx_train = np.sort(melange[nb_validation:])

    limite = agent.max_pas
    rng = np.random.default_rng(args.seed)
    q_couts = couts_q(departs, transitions, env.etats_objectif, limite, q)
    reseau_couts = couts_reseau(
        departs, transitions, env.etats_objectif, limite, p,
        args.repetitions, rng
    )

    resultats = []
    groupes = [
        ("Entraînement", idx_train),
        ("Validation", idx_val),
        ("Global", np.arange(len(departs))),
    ]
    DOSSIER_GRAPHIQUES.mkdir(parents=True, exist_ok=True)
    csv_path = DOSSIER_GRAPHIQUES / "comparaison_pilotage.csv"
    print(f"Limite : {limite} mouvements | Penalite echec : {limite + 1}")
    print(f"Reseau : {args.repetitions} repetitions par depart | seed {args.seed}")
    with csv_path.open("w", newline="", encoding="utf-8-sig") as fichier:
        writer = csv.writer(fichier, delimiter=";")
        writer.writerow(["ensemble", "politique", "etats_initiaux",
                         "reussites", "trajectoires", "taux_reussite_pct",
                         "cout_moyen_penalise"])
        for nom, idx in groupes:
            stats_q = statistiques(q_couts[idx], limite)
            stats_r = statistiques(reseau_couts[idx], limite)
            etiquette = f"{nom}\n({len(idx)} états)"
            resultats.append((etiquette, stats_q, stats_r))
            print(f"\n{nom} : {len(idx)} etats initiaux")
            for methode, stats in [("Q-table", stats_q), ("Reseau", stats_r)]:
                n, total, taux, cout = stats
                print(f"  {methode:<9} : {n}/{total} | {taux:.2f} % | cout {cout:.3f}")
                writer.writerow([nom, methode, len(idx), n, total,
                                 f"{taux:.6f}", f"{cout:.6f}"])

    graphique(resultats, 2, "Taux de réussite du pilotage",
               "Cible atteinte (%)", "3_comparaison_reussite.png", 110, " %")
    graphique(resultats, 3, "Coût moyen des trajectoires",
               f"Mouvements (échec = {limite + 1})",
               "4_comparaison_cout.png", (limite + 1) * 1.1)

    print(f"\nGraphiques et CSV : {DOSSIER_GRAPHIQUES}")
    if args.sans_affichage:
        plt.close("all")
    else:
        plt.show()


if __name__ == "__main__":
    main()
