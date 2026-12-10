"""Diagnostiquer les acteurs deja entraines, sans modifier leurs poids.

Depuis la racine du depot : py -m experiences.diagnostic_acteurs
Les trajectoires sont gloutonnes, avec le meme horizon que reseau_bras.py.
"""
from collections import Counter
import csv

import keras
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import numpy as np

from experiences.reseau_bras import (
    CHEMIN_Q, DOSSIER_MODELES, DOSSIER_GRAPHIQUES, transformer_angles,
)
from experiences.animation_bras import creer_agent


def analyser(env, departs, q, actions, probabilites, gamma, max_pas):
    """Simuler sans apprentissage et identifier les cycles effectivement rencontres."""
    resultats = []
    cycles = Counter()
    for depart in departs:
        etat = env.reset(etat_depart=int(depart))
        vus = {}
        chemin = []
        cycle = None
        G = 0.0
        facteur = 1.0
        termine = False
        for n in range(1, max_pas + 1):
            if cycle is None:
                if etat in vus:
                    cycle = tuple(sorted(chemin[vus[etat]:]))
                else:
                    vus[etat] = len(chemin)
                    chemin.append(etat)
            action = int(actions[etat])
            etat, recompense, termine = env.step(action)
            G += facteur * recompense
            facteur *= gamma
            if termine:
                break
        # Detecter aussi un cycle ferme au dernier mouvement.
        if not termine and cycle is None and etat in vus:
            cycle = tuple(sorted(chemin[vus[etat]:]))
        statut = "succes" if termine else ("boucle" if cycle else "limite")
        if statut == "boucle":
            cycles[cycle] += 1
        a = int(actions[depart])
        q_max = float(q[depart].max())
        confiance = float(probabilites[depart, a]) if probabilites is not None else None
        resultats.append(dict(
            depart=int(depart), theta1=env.angles(int(depart))[0],
            theta2=env.angles(int(depart))[1], action=a, action_q=int(np.argmax(q[depart])),
            choix_optimal=bool(q[depart, a] == q_max),
            regret_q=q_max - float(q[depart, a]), confiance=confiance,
            statut=statut, cout=n if termine else max_pas + 1, retour=G,
            cycle=",".join(map(str, cycle)) if cycle else "",
        ))
    return resultats, cycles


def bilan(nom, env, q, actions, resultats, cycles):
    n = len(resultats)
    succes = [r for r in resultats if r["statut"] == "succes"]
    nb_boucles = sum(cycles.values())
    nb_limite = n - len(succes) - nb_boucles
    print(f"\n=== {nom} ===")
    print(f"Choix optimaux : {100*np.mean([r['choix_optimal'] for r in resultats]):.3f} %")
    print(f"Succes : {len(succes)}/{n} | Echecs par boucle : {nb_boucles} | Limite : {nb_limite}")
    print(f"Cout moyen : {np.mean([r['cout'] for r in resultats]):.6f}")
    print(f"Retour moyen : {np.mean([r['retour'] for r in resultats]):.6f}")
    print(f"Cout des succes seuls : {np.mean([r['cout'] for r in succes]):.3f}" if succes else "Aucun succes")
    print(f"Regret Q glouton moyen : {np.mean([r['regret_q'] for r in resultats]):.6f}")
    print(f"Erreurs a confiance >= 95 % : {sum(not r['choix_optimal'] and r['confiance'] is not None and r['confiance'] >= .95 for r in resultats)}")
    print(f"Cycles distincts : {len(cycles)}")
    print("Actions choisies par etat :", dict(Counter(env.noms_actions[int(actions[r['depart']])] for r in resultats)))
    for cycle, bassin in cycles.most_common(5):
        print(f"  Cycle de {len(cycle)} etats, {bassin} departs bloques :")
        for s in cycle:
            a = int(actions[s])
            t = env.reset(etat_depart=s)
            suivant, _, _ = env.step(a)
            print(f"    {env.angles(s)} -> {env.angles(suivant)} | {env.noms_actions[a]} | "
                  f"Q choisie={q[s,a]:.3f}, Q max={q[s].max():.3f}")


def main():
    agent = creer_agent(mode="distance", nb_actions=9, entrainer=False)
    env = agent.env
    q = np.load(CHEMIN_Q, allow_pickle=False)
    if q.shape != agent.Q.shape or not np.isfinite(q).all():
        raise ValueError("Q-table incompatible.")
    departs = list(env.etats_depart)
    X = transformer_angles(np.asarray([env.angles(s) for s in range(env.nb_etats)]))
    politiques = [("Q-table", np.argmax(q, axis=1), None)]
    for nom, fichier in [
        ("Acteur 1", "bras_trigo.keras"),
        ("Acteur 2", "bras_trigo_q.keras"),
        ("Acteur 3", "bras_trigo_q_soft.keras"),
    ]:
        chemin = DOSSIER_MODELES / fichier
        if not chemin.is_file():
            raise FileNotFoundError(f"Modele absent : {chemin}. Entrainement requis une seule fois.")
        modele = keras.models.load_model(chemin, compile=False)
        p = np.asarray(modele(X, training=False))
        if p.shape != q.shape or not np.isfinite(p).all():
            raise ValueError(f"Sorties invalides : {nom}")
        politiques.append((nom, np.argmax(p, axis=1), p))

    DOSSIER_GRAPHIQUES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), layout="constrained")
    cmap = ListedColormap(["#27895c", "#d64b45", "#e7ac39", "#234b83"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
    toutes = []
    for ax, (nom, actions, p) in zip(axes.flat, politiques):
        resultats, cycles = analyser(env, departs, q, actions, p, agent.gamma, agent.max_pas)
        bilan(nom, env, q, actions, resultats, cycles)
        toutes.extend(dict(politique=nom, **r) for r in resultats)
        carte = np.full(env.nb_etats, 3, dtype=int)
        for r in resultats:
            carte[r["depart"]] = {"succes": 0, "boucle": 1, "limite": 2}[r["statut"]]
        ax.imshow(carte.reshape(len(env.angles_theta1), len(env.angles_theta2)), origin="lower",
                  cmap=cmap, norm=norm, extent=(-5, 355, -5, 355), interpolation="nearest")
        ax.set(title=nom, xlabel="theta2 (degres)", ylabel="theta1 (degres)")
        ax.set_xticks(range(0, 360, 60))
        ax.set_yticks(range(0, 360, 60))
        # Un marqueur noir sur chaque etat appartenant a un cycle.
        for cycle in cycles:
            for s in cycle:
                a, b = env.angles(s)
                ax.plot(b, a, "k.", markersize=3)
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(cmap.colors,
                ["Succes", "Echec par boucle", "Limite sans cycle", "Cible"])],
                loc="outside lower center", ncol=4)
    fig.suptitle("Bassins des trajectoires gloutonnes (points noirs : etats des cycles)")
    destination = DOSSIER_GRAPHIQUES / "10_diagnostic_boucles.png"
    fig.savefig(destination, dpi=160)
    csv_path = DOSSIER_GRAPHIQUES / "diagnostic_etats.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as fichier:
        writer = csv.DictWriter(fichier, fieldnames=list(toutes[0]))
        writer.writeheader()
        writer.writerows(toutes)
    print(f"\nCarte : {destination}\nDonnees : {csv_path}")
    plt.show()


if __name__ == "__main__":
    main()
