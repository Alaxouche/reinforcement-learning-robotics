"""Animer cinq trajets du bras : Q-table et deux reseaux (argmax / tirage).

Depuis la racine du depot :
    py -m experiences.comparer_trajectoires
    py -m experiences.comparer_trajectoires --theta1 120 --theta2 70 --gif
    py -m experiences.comparer_trajectoires --aleatoire --seed 10

Les fichiers .keras doivent deja exister (crees par experiences.reseau_bras).
Aucun entrainement n'est effectue et la Q-table n'est jamais modifiee.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle
import numpy as np

from experiences.animation_bras import angles_continus, creer_agent, points_bras
from experiences.suivi_apprentissage import preparer_transitions

DOSSIER = Path(__file__).resolve().parent
CHEMIN_Q = DOSSIER / "q_tables" / "meilleure_q_9.npy"
DOSSIER_MODELES = DOSSIER / "modeles_reseau"
DOSSIER_ANIMATIONS = DOSSIER / "animations"


def trajectoire(depart, transitions, cibles, max_pas, actions=None,
               probabilites=None, rng=None):
    """Suivre une politique fixe ou tirer une action a chaque mouvement.

    Retourne les etats visites, les actions jouees et la cause de l'arret.
    En argmax, une boucle est detectee sans continuer inutilement jusqu'a 50.
    """
    if (actions is None) == (probabilites is None):
        raise ValueError("Donner soit des actions fixes, soit des probabilites.")
    if probabilites is not None and rng is None:
        raise ValueError("Un generateur aleatoire est necessaire pour le tirage.")

    etats = [int(depart)]
    mouvements = []
    deja_vus = {int(depart)}
    etat = int(depart)
    objectifs = set(cibles)

    for _ in range(max_pas):
        if etat in objectifs:
            return etats, mouvements, "reussite"

        if actions is not None:
            action = int(actions[etat])
        else:
            # Le vecteur de probabilites depend de l'etat ACTUEL.
            action = int(rng.choice(probabilites.shape[1], p=probabilites[etat]))

        suivant = int(transitions[etat][action])
        mouvements.append(action)
        etats.append(suivant)

        if suivant in objectifs:
            return etats, mouvements, "reussite"
        if actions is not None and suivant in deja_vus:
            return etats, mouvements, "boucle"

        deja_vus.add(suivant)
        etat = suivant

    return etats, mouvements, "limite"


def charger_probabilites(env):
    """Charger les deux reseaux sauvegardes et predire les 1296 etats une fois."""
    # Importer Keras ici seulement : le chargement ne lance aucun fit().
    import keras

    angles = np.asarray([env.angles(s) for s in range(env.nb_etats)],
                        dtype="float32")
    rad = np.deg2rad(angles)
    trigo = np.column_stack((np.cos(rad[:, 0]), np.sin(rad[:, 0]),
                             np.cos(rad[:, 1]), np.sin(rad[:, 1]))).astype("float32")

    sorties = {}
    for nom, donnees in (("angles", angles), ("trigo", trigo)):
        chemin = DOSSIER_MODELES / f"bras_{nom}.keras"
        if not chemin.is_file():
            raise FileNotFoundError(
                f"Reseau introuvable : {chemin}\n"
                "Lancer d'abord : py -m experiences.reseau_bras\n"
                "Cela entraine les reseaux, mais ne recree pas la Q-table."
            )
        reseau = keras.models.load_model(chemin, compile=False)
        p = np.asarray(reseau.predict(donnees, verbose=0), dtype=float)
        if p.shape != (env.nb_etats, env.nb_actions):
            raise ValueError(f"Sorties du reseau {nom} : taille inattendue {p.shape}.")
        if not np.isfinite(p).all() or (p < -1e-8).any():
            raise ValueError(f"Probabilites invalides pour le reseau {nom}.")
        p = np.maximum(p, 0)
        sommes = p.sum(axis=1, keepdims=True)
        if (sommes <= 0).any():
            raise ValueError(f"Probabilites nulles pour le reseau {nom}.")
        sorties[nom] = p / sommes
    return sorties


def animer(env, depart, parcours, fps=15, images_par_mouvement=3,
           gif=False, sans_affichage=False):
    """Afficher les cinq bras cote a cote et garder leur trace visible."""
    fond = "#0c1424"
    couleurs = ["#42c5f5", "#eab15f", "#fb7185", "#a78bfa", "#34d399"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), facecolor=fond,
                             layout="constrained")
    fig.suptitle("Meme depart : Q-table et reseaux de neurones",
                 color="white", fontsize=18, fontweight="bold")
    ax_info = axes.flat[-1]
    ax_info.axis("off")
    ax_info.text(0.06, 0.88, f"Depart : {env.angles(depart)}",
                 color="white", fontsize=16, transform=ax_info.transAxes)
    ax_info.text(0.06, 0.70, "5 trajectoires, meme position initiale\n"
                 "Q-table : meilleure action\n"
                 "Argmax : action la plus probable\n"
                 "Tirage : action tiree selon les probabilites",
                 color="#cbd5e1", fontsize=12, linespacing=1.6,
                 transform=ax_info.transAxes, va="top")
    ax_info.text(0.06, 0.22, "Cible : cercle vert | Limite : 50 mouvements\n"
                 "Aucun poids et aucune valeur Q modifies",
                 color="#8ad5b6", fontsize=11,
                 transform=ax_info.transAxes, va="top")

    elements = []
    for ax, (nom, etats, actions, resultat), couleur in zip(
            axes.flat, parcours, couleurs):
        ax.set_facecolor(fond)
        ax.set_aspect("equal", adjustable="box")
        limite = env.l1 + env.l2 + 0.25
        ax.set_xlim(-limite, limite)
        ax.set_ylim(-limite, limite)
        ax.grid(alpha=0.15, color="#a6b1c6")
        ax.tick_params(colors="#94a3b8", labelsize=8)
        ax.set_title(nom, color=couleur, fontsize=13, fontweight="bold")
        ax.add_patch(Circle(env.cible, env.tolerance, edgecolor="#86efac",
                            facecolor="#22c55e", alpha=0.27, linewidth=2))
        ax.plot(*env.cible, marker="x", color="#86efac", markersize=8)
        bras, = ax.plot([], [], "o-", color=couleur, lw=3, markersize=5)
        trace, = ax.plot([], [], "-", color=couleur, lw=1.6, alpha=0.5)
        info = ax.text(0.03, 0.04, "", color="white", fontsize=10,
                       transform=ax.transAxes, va="bottom")
        poses = angles_continus(env, etats, actions)
        pointes = [points_bras((env.l1, env.l2), a)[2] for a in poses]
        elements.append((bras, trace, info, poses, pointes, actions, resultat))

    maximum = max(len(actions) for _, _, actions, _ in parcours)
    nb_images = maximum * images_par_mouvement + fps  # pause finale de 1 s

    def dessiner(image):
        for bras, trace, info, poses, pointes, actions, resultat in elements:
            pas = min(image // images_par_mouvement, len(actions))
            if pas == len(actions):
                angles = poses[-1]
            else:
                proportion = (image % images_par_mouvement) / images_par_mouvement
                precedent = np.asarray(poses[pas], dtype=float)
                suivant = np.asarray(poses[pas + 1], dtype=float)
                angles = precedent + proportion * (suivant - precedent)

            origine, coude, pointe = points_bras((env.l1, env.l2), angles)
            bras.set_data([origine[0], coude[0], pointe[0]],
                          [origine[1], coude[1], pointe[1]])
            visibles = pointes[:pas + 1] + [pointe]
            trace.set_data([p[0] for p in visibles], [p[1] for p in visibles])

            if pas == len(actions):
                texte = (f"Cible atteinte en {pas} mouvements" if resultat == "reussite"
                         else f"Echec : {'boucle' if resultat == 'boucle' else '50 mouvements'}")
            else:
                texte = f"Mouvement {pas + 1} / {len(actions)}"
            info.set_text(texte)
        return []

    animation = FuncAnimation(fig, dessiner, frames=nb_images,
                              interval=1000 / fps, blit=False, repeat=False)
    if gif:
        DOSSIER_ANIMATIONS.mkdir(parents=True, exist_ok=True)
        chemin = DOSSIER_ANIMATIONS / "comparaison_trajectoires.gif"
        animation.save(chemin, writer=PillowWriter(fps=fps), dpi=80)
        print(f"GIF enregistre : {chemin}")
    if not sans_affichage:
        plt.show()
    else:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Comparer les trajets Q et reseaux.")
    parser.add_argument("--theta1", type=int, default=180)
    parser.add_argument("--theta2", type=int, default=90)
    parser.add_argument("--aleatoire", action="store_true",
                        help="Choisir un depart au hasard parmi les 1294")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--gif", action="store_true",
                        help="Enregistrer aussi un GIF dans experiences/animations/")
    parser.add_argument("--sans-affichage", action="store_true")
    args = parser.parse_args()
    if args.sans_affichage and not args.gif:
        parser.error("--sans-affichage necessite --gif")

    if not CHEMIN_Q.is_file():
        raise FileNotFoundError(f"Q-table de reference introuvable : {CHEMIN_Q}")
    agent = creer_agent(mode="distance", nb_actions=9, entrainer=False)
    env = agent.env
    q = np.load(CHEMIN_Q, allow_pickle=False)
    if q.shape != agent.Q.shape or not np.isfinite(q).all():
        raise ValueError(f"Q-table invalide : forme attendue {agent.Q.shape}.")
    transitions = preparer_transitions(env)
    probabilites = charger_probabilites(env)

    if args.aleatoire:
        depart = int(np.random.default_rng(args.seed).choice(env.etats_depart))
    else:
        a1, a2 = args.theta1 % 360, args.theta2 % 360
        if a1 not in env.angles_theta1 or a2 not in env.angles_theta2:
            parser.error("Les angles doivent etre des multiples de 10 degres.")
        depart = env.angles_theta1.index(a1) * env.nb_theta2 + env.angles_theta2.index(a2)
        if depart in env.etats_objectif:
            parser.error("Cette position touche deja la cible : changer les angles.")

    # Meme depart pour tous. Les deux tirages ont des generateurs independants.
    choix = [
        ("Q-table de reference", dict(actions=np.argmax(q, axis=1))),
        ("Angles + argmax", dict(actions=np.argmax(probabilites["angles"], axis=1))),
        ("Angles + tirage", dict(probabilites=probabilites["angles"],
                                 rng=np.random.default_rng(args.seed))),
        ("Trigo + argmax", dict(actions=np.argmax(probabilites["trigo"], axis=1))),
        ("Trigo + tirage", dict(probabilites=probabilites["trigo"],
                                rng=np.random.default_rng(args.seed + 1))),
    ]
    parcours = []
    print(f"Meme depart pour tous : {env.angles(depart)}")
    for nom, options in choix:
        etats, mouvements, resultat = trajectoire(
            depart, transitions, env.etats_objectif, agent.max_pas, **options
        )
        cout = len(mouvements) if resultat == "reussite" else agent.max_pas + 1
        print(f"{nom:<24} : {len(mouvements):>2} mouvements, "
              f"{resultat}, cout penalise {cout}")
        parcours.append((nom, etats, mouvements, resultat))

    animer(env, depart, parcours, gif=args.gif, sans_affichage=args.sans_affichage)


if __name__ == "__main__":
    main()
