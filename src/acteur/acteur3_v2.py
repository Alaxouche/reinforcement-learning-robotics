"""Acteur 3.v2 : reseau et optimisation entierement en NumPy."""

import numpy as np


def encoder_etats(env, etats):
    angles = np.asarray([env.angles(int(s)) for s in etats])
    t1, t2 = np.deg2rad(angles).T
    return np.column_stack([np.cos(t1), np.sin(t1),
                            np.cos(t2), np.sin(t2)]).astype(np.float32)


def creer_reseau(nb_actions=9, graine=42, poids_initiaux=None):
    # W1, b1, W2, b2, W3, b3. Glorot uniforme si aucun poids fourni.
    if poids_initiaux is not None:
        return [np.array(w, dtype=np.float32, copy=True) for w in poids_initiaux]
    rng = np.random.default_rng(graine)
    poids = []
    for n, m in [(4, 16), (16, 16), (16, nb_actions)]:
        limite = np.sqrt(6.0 / (n + m))
        poids.extend([rng.uniform(-limite, limite, (n, m)).astype(np.float32),
                      np.zeros(m, dtype=np.float32)])
    return poids


def propagation(X, poids):
    W1, b1, W2, b2, W3, b3 = poids
    z1 = X @ W1 + b1
    h1 = np.maximum(z1, 0)
    z2 = h1 @ W2 + b2
    h2 = np.maximum(z2, 0)
    z3 = h2 @ W3 + b3
    e = np.exp(z3 - z3.max(axis=1, keepdims=True))
    p = e / e.sum(axis=1, keepdims=True)
    return z1, h1, z2, h2, p


def predire(poids, X):
    return propagation(np.asarray(X, dtype=np.float32), poids)[-1]


def perte_et_gradients(X, q, poids):
    W1, b1, W2, b2, W3, b3 = poids
    z1, h1, z2, h2, p = propagation(X, poids)
    q_moy = np.sum(p * q, axis=1, keepdims=True)
    loss = -q_moy.mean()
    # dL/dz3 : gradient du Softmax et de la loss, moyenne du batch.
    dz3 = p * (q_moy - q) / len(X)
    dW3, db3 = h2.T @ dz3, dz3.sum(axis=0)
    dz2 = (dz3 @ W3.T) * (z2 > 0)
    dW2, db2 = h1.T @ dz2, dz2.sum(axis=0)
    dz1 = (dz2 @ W2.T) * (z1 > 0)
    dW1, db1 = X.T @ dz1, dz1.sum(axis=0)
    return loss, p, [dW1, db1, dW2, db2, dW3, db3]


def apprendre(env, q_table, nb_epoques=1000, graine=42,
              taux_apprentissage=0.001, verbose=1, poids_initiaux=None):
    etats = np.asarray(env.etats_depart, dtype=int)
    X = encoder_etats(env, etats)
    q = np.asarray(q_table[etats], dtype=np.float32)
    poids = creer_reseau(env.nb_actions, graine, poids_initiaux)
    m = [np.zeros_like(w) for w in poids]
    v = [np.zeros_like(w) for w in poids]
    beta1, beta2, epsilon = 0.9, 0.999, 1e-7
    historique = {"loss": [], "accuracy": []}

    for t in range(1, nb_epoques + 1):
        loss, p, gradients = perte_et_gradients(X, q, poids)
        historique["loss"].append(float(loss))
        historique["accuracy"].append(float(np.mean(p.argmax(1) == q.argmax(1))))
        # Adam, meme convention epsilon que Keras, sans autodifferentiation.
        alpha = taux_apprentissage * np.sqrt(1 - beta2**t) / (1 - beta1**t)
        for i, g in enumerate(gradients):
            m[i] += (1 - beta1) * (g - m[i])
            v[i] += (1 - beta2) * (g * g - v[i])
            poids[i] -= alpha * m[i] / (np.sqrt(v[i]) + epsilon)
        if verbose and (t == 1 or t % 100 == 0 or t == nb_epoques):
            print(f"Epoque {t}/{nb_epoques} - loss : {loss:.6f}")
    return poids, historique


def probabilites(poids, env, etat):
    p = predire(poids, encoder_etats(env, [etat]))[0].astype(np.float64)
    return p / p.sum()


def meilleure_action(poids, env, etat):
    return int(np.argmax(probabilites(poids, env, etat)))


def choisir_action(poids, env, etat, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    return int(rng.choice(env.nb_actions, p=probabilites(poids, env, etat)))


if __name__ == "__main__":
    from pathlib import Path
    from experiences.animation_bras import creer_agent

    chemin_q = Path(__file__).resolve().parents[2] / "experiences/q_tables/meilleure_q_9.npy"
    agent = creer_agent(mode="distance", nb_actions=9, charger_q=chemin_q,
                        entrainer=False)
    apprendre(agent.env, agent.Q)
