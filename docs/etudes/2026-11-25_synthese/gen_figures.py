"""Figures (figs/*.pdf) et fragments LaTeX (gen/*.tex) du rapport de recherche, calculés depuis le moteur
(src/matrix_chess) et depuis les données figées des incréments 1 et 2. Aucune valeur n'est recopiée à la main,
sauf les pertes par profondeur de l'agent 3, citées depuis le rapport de l'incrément 1.

Lancer depuis la racine : python docs/etudes/2026-11-25_synthese/gen_figures.py
"""

import csv
import math
import os
import shutil
import sys
from statistics import mean

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patches  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
ETUDES = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import torch  # noqa: E402

from src.matrix_chess import gpu_engine as ge  # noqa: E402
from src.matrix_chess import reduced  # noqa: E402
from src.matrix_chess.engine import (KING, KING_DIRS, KNIGHT_DIRS, ORTHO_DIRS, WHITE, Game,  # noqa: E402
                                     attacked_by, in_check, move_matrix, piece_moves, ray_attacks,
                                     reverse_matrix, shift, step_attacks, to_uci)
from src.matrix_chess.impose import impose  # noqa: E402
from src.matrix_chess.invert_full_game import extended_matrix  # noqa: E402
from src.matrix_chess.retro import is_smothered_mate, predecessors  # noqa: E402

C = ["#2a78d6", "#eb6834", "#1baf7a"]
VIOLET = "#9a5bd0"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
POS, NEG = "#d9e7f8", "#fbe2d3"  # cases de valeur positive (blancs) / négative (noirs)
LIGHT, DARK = "#f0d9b5", "#b58863"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "legend.frameon": False, "savefig.bbox": "tight",
                     "font.family": "DejaVu Sans"})
GLYPH = {1: "♟", 2: "♞", 3: "♝", 4: "♜", 5: "♛", 6: "♚"}
FILES = "abcdefgh"
DEV = "cpu"
PLANS_NOMS = ([f"{d}{k}" for d in ("NO", "NE", "SO", "SE", "N", "S", "O", "E") for k in range(1, 8)]
              + [f"C{k}" for k in range(1, 9)] + ["P1", "P2", "PxO", "PxE", "O-O", "O-O-O"])


def name(idx):
    return f"{FILES[idx % 8]}{8 - idx // 8}"


def idx(s):
    return 8 * (8 - int(s[1])) + FILES.index(s[0])


def play(*ucis, g=None):
    g = g or Game()
    for u in ucis:
        g.push(next(m for m in g.legal_moves() if to_uci(m) == u))
    return g


def find(g, uci):
    return next(m for m in g.legal_moves() if to_uci(m) == uci)


def position(pieces):
    """Plateau 8×8 depuis {case: valeur}, par exemple {"e1": 6, "e8": -6}."""
    b = np.zeros((8, 8), int)
    for s, v in pieces.items():
        b[idx(s) // 8, idx(s) % 8] = v
    return b


def save(fig, nom):
    fig.savefig(os.path.join(HERE, "figs", nom + ".pdf"))
    plt.close(fig)


def write(nom, texte):
    open(os.path.join(HERE, "gen", nom + ".tex"), "w").write(texte.strip() + "\n")


def pm(M, fmt=lambda x: str(int(x))):
    return "\\begin{pmatrix}" + " \\\\ ".join(" & ".join(fmt(x) for x in r) for r in M) + "\\end{pmatrix}"


def fr(x, fmt):
    return format(float(x), fmt).replace(".", "{,}")


def milliers(n):
    return f"{int(n):,}".replace(",", "\\,")


def lire(*chemin):
    return list(csv.DictReader(open(os.path.join(ETUDES, *chemin))))


# ----------------------------------------------------------------------------------------------- dessins

def board(ax, b, title="", mask=None, arrow=None, labels=None, colors=None, size=17, coords=True):
    """Échiquier : pièces de b, points sur mask, flèche (f, t) en indices, labels/colors par case."""
    for i in range(8):
        for j in range(8):
            ax.add_patch(plt.Rectangle((j, 7 - i), 1, 1, color=LIGHT if (i + j) % 2 == 0 else DARK, lw=0))
            if colors is not None and colors.get(8 * i + j):
                ax.add_patch(plt.Rectangle((j, 7 - i), 1, 1, color=colors[8 * i + j], alpha=.75, lw=0))
            v = int(b[i, j])
            if mask is not None and mask[i, j]:  # case vide : un point ; prise : un anneau au-dessus de la pièce
                ax.add_patch(plt.Circle((j + .5, 7 - i + .5), .17, color=C[0], alpha=.9) if not v else
                             plt.Circle((j + .5, 7 - i + .5), .44, fill=False, ec=C[0], lw=2.2, zorder=5))
            if v:
                ax.text(j + .5, 7 - i + .47, GLYPH[abs(v)], ha="center", va="center", fontsize=size,
                        color="black" if v < 0 else "white",
                        path_effects=[pe.withStroke(linewidth=2, foreground="white" if v < 0 else "black")])
            if labels is not None and labels.get(8 * i + j) is not None:
                ax.text(j + .95, 7 - i + .06, labels[8 * i + j], ha="right", va="bottom", fontsize=5.5,
                        color=INK, bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=.85))
    if arrow:
        f, t = arrow
        ax.annotate("", xy=(t % 8 + .5, 7 - t // 8 + .5), xytext=(f % 8 + .5, 7 - f // 8 + .5),
                    arrowprops=dict(arrowstyle="-|>", color=C[1], lw=2.2, mutation_scale=12))
    ax.set_xlim(0, 8), ax.set_ylim(0, 8), ax.set_aspect("equal")
    if coords:
        ax.set_xticks(np.arange(8) + .5, list(FILES), fontsize=6)
        ax.set_yticks(np.arange(8) + .5, [str(r) for r in range(1, 9)], fontsize=6)
    else:
        ax.set_xticks([]), ax.set_yticks([])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=8)


def grid(ax, M, title="", fmt="{:d}", hi=None, size=7, ticks=True):
    """Vue matrice : entier par cellule, ligne i=0 en haut ; fond bleu si > 0, orange si < 0, ou hi."""
    M = np.asarray(M)
    n, m = M.shape
    for i in range(n):
        for j in range(m):
            v = M[i, j]
            fc = (hi(i, j, v) or "white") if hi is not None else POS if v > 0 else NEG if v < 0 else "white"
            ax.add_patch(plt.Rectangle((j, n - 1 - i), 1, 1, fc=fc, ec=GRID, lw=.5))
            if fmt:
                ax.text(j + .5, n - 1 - i + .5, fmt.format(int(v)), ha="center", va="center", fontsize=size,
                        color=INK if v else "#9a9893")
    ax.set_xlim(0, m), ax.set_ylim(0, n), ax.set_aspect("equal")
    if ticks:
        ax.set_xticks(np.arange(m) + .5, range(m), fontsize=5.5)
        ax.set_yticks(np.arange(n) + .5, range(n - 1, -1, -1), fontsize=5.5)
        ax.xaxis.tick_top()
    else:
        ax.set_xticks([]), ax.set_yticks([])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=8, pad=12 if ticks else 4)


def ones(color):
    return lambda i, j, v: color if v else None


def big(ax, T, special, title):
    """Image d'une matrice 64×64 : gris = 1 diagonal, rouge = 0 diagonal, bleu = coefficient hors diagonale."""
    n = T.shape[0]
    img = np.ones((n, n, 3))
    d = np.diag(T)
    img[np.arange(n), np.arange(n)] = np.where(d[:, None] != 0, (.80, .80, .80), (.92, .35, .30))
    img[(T != 0) & ~np.eye(n, dtype=bool)] = (.16, .47, .84)
    ax.imshow(img, interpolation="nearest")
    for s in special:
        ax.annotate(name(s), (s, s), fontsize=5.5, color="#a3261b", ha="left", xytext=(4, 2), textcoords="offset points")
    ax.set_xticks(range(0, n, 8)), ax.set_yticks(range(0, n, 8))
    ax.tick_params(labelsize=5.5, length=2)
    ax.set_title(title, fontsize=8)


def boite(ax, x, y, w, h, titre, sous_titre, couleur):
    ax.add_patch(matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03", fc="white", ec=couleur,
                                                   lw=1.6, zorder=3))
    ax.text(x + w / 2, y + h * .64, titre, ha="center", va="center", fontsize=8, weight="bold", zorder=4)
    ax.text(x + w / 2, y + h * .28, sous_titre, ha="center", va="center", fontsize=7, color=MUTED, zorder=4)


def fleche(ax, a, b, **kw):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2, shrinkA=0, shrinkB=0, **kw))


# ----------------------------------------------------------------------------------------------- vue d'ensemble

def vue_ensemble():
    etapes = [("Lot de positions", "$B$ : $(N, 65)$"), ("70 plans de coups", "masque $(N, 70, 64)$"),
              ("Décodage", "coups $(M, 6)$"), ("Application", "$b' = T\\,b$, par lots"),
              ("Légalité", "vue depuis le roi"), ("Fils légaux", "$(M', 65)$")]
    w, h, gap, y = 1.62, .8, .38, 2.2
    xs = [i * (w + gap) for i in range(len(etapes))]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    for k, (x, (t, s)) in enumerate(zip(xs, etapes)):
        boite(ax, x, y, w, h, t, s, C[0])
        if k:
            fleche(ax, (xs[k - 1] + w + .03, y + h / 2), (x - .03, y + h / 2))
    ax.annotate("", xy=(xs[0] + w / 2, y + h + .05), xytext=(xs[-1] + w / 2, y + h + .05),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2, connectionstyle="arc3,rad=0.12"))
    ax.text((xs[0] + xs[-1] + w) / 2, y + h + .78, "les fils deviennent le lot du niveau suivant", ha="center",
            fontsize=7, color=MUTED)
    a, z = xs[1], xs[4] + w
    ax.plot([a, a, z, z], [y - .12, y - .2, y - .2, y - .12], color=VIOLET, lw=1.2)
    ax.text((a + z) / 2, y - .42, "étapes fusionnées dans le noyau CUDA : un fil d'exécution par position",
            ha="center", fontsize=7, color=VIOLET)
    boite(ax, xs[1], .25, xs[5] + w - xs[1], h + .1, "Recherche alpha-bêta par lots",
          "tri des fils, vagues, une fenêtre $(\\alpha, \\beta)$ par position, maximum par groupe de frères", C[1])
    fleche(ax, (xs[5] + w / 2, y - .03), (xs[5] + w / 2, .25 + h + .13))
    boite(ax, xs[0], .25, w, h + .1, "Coup joué", "meilleur fils", C[2])
    fleche(ax, (xs[1] - .03, .25 + (h + .1) / 2), (xs[0] + w + .03, .25 + (h + .1) / 2))
    ax.set_xlim(-.15, xs[-1] + w + .15), ax.set_ylim(0, y + h + 1.0), ax.axis("off")
    save(fig, "vue_ensemble")


# ----------------------------------------------------------------------------------------------- théorie

def plateau():
    g = Game()
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.4))
    board(ax[0], g.board, "L'échiquier")
    grid(ax[1], g.board, "La matrice $B\\in\\mathbb{Z}^{8\\times 8}$ (ligne $i$, colonne $j$)")
    grid(ax[2], np.arange(64).reshape(8, 8), "Indice aplati $8i+j$ de chaque case", hi=lambda i, j, v: "#f3f2ee",
         size=6.5)
    for i in range(8):
        for j in range(8):
            ax[2].text(j + .5, 7 - i + .16, name(8 * i + j), ha="center", fontsize=4.5, color=MUTED)
    save(fig, "plateau")


def S(d):
    """Matrice de décalage 8×8 : (S(d) M)[i] = M[i − d], zéro hors plateau."""
    return np.eye(8, k=-d, dtype=int)


def decalage():
    pos = np.zeros((8, 8), int)
    pos[idx("d4") // 8, idx("d4") % 8] = 1
    for dr, dc in KING_DIRS + KNIGHT_DIRS:
        assert np.array_equal(shift(pos, dr, dc), S(dr) @ pos @ S(dc).T), "décalage = S_dr P S_dc^T"
    pawns = (Game().board == 1).astype(int)
    fig, ax = plt.subplots(1, 4, figsize=(11, 3.1))
    grid(ax[0], pos, "$P$ : un 1 en d4", hi=ones(C[0] + "55"))
    grid(ax[1], shift(pos, -1, 0), "$\\mathrm{shift}(P,-1,0)$ : un pas vers le nord", hi=ones(C[0] + "55"))
    grid(ax[2], shift(pos, -2, 1), "$\\mathrm{shift}(P,-2,+1)$ : saut de cavalier", hi=ones(C[0] + "55"))
    grid(ax[3], shift(pawns, -1, 0), "$\\mathrm{shift}(\\text{pions blancs},-1,0)$", hi=ones(C[2] + "66"))
    save(fig, "decalage")


def plan_de(f, t, kind, color, also):
    """Indice du plan (parmi 70) auquel appartient le coup f -> t."""
    d = (t // 8 - f // 8, t % 8 - f % 8)
    if also is not None:
        return 68 if d[1] == 2 else 69
    offs = ge.plane_offsets(color)
    rng = range(64, 68) if kind == 1 else range(56, 64) if kind == 2 else range(56)
    return next(p for p in rng if offs[p] == d)


def D(c):
    """Matrice qui vide la case c : I − E_cc."""
    m = np.eye(64, dtype=np.int64)
    m[c, c] = 0
    return m


def ecriture(mv):
    """Écriture compacte de la matrice d'un coup, vérifiée contre move_matrix."""
    f, t, promo, ec, also = mv
    s = f"T^{{({promo})}}_{{{f}\\to {t}}}" if promo else f"T_{{{f}\\to {t}}}"
    M = move_matrix(f, t, promo=promo)
    if ec is not None:
        s, M = s + f"\\,D_{{{ec}}}", M @ D(ec)
    if also is not None:
        s, M = s + f"\\,T_{{{also[0]}\\to {also[1]}}}", M @ move_matrix(*also)
    assert np.array_equal(M, move_matrix(f, t, promo=promo, extra_clear=ec, also=also)), "factorisation de T"
    return s


PIECES = [  # (pièce, position {case: valeur}, case de la pièce, coup d'exemple, coups légaux attendus)
    ("Pion", {"h1": 6, "h8": -6, "e2": 1, "d3": -2}, "e2", "e2e4", 3),
    ("Cavalier", {"h1": 6, "h8": -6, "d4": 2, "e6": 1, "c6": -1}, "d4", "d4f5", 7),
    ("Fou", {"h1": 6, "h8": -6, "d4": 3, "f6": 1, "b6": -1}, "d4", "d4b6", 9),
    ("Tour", {"e1": 6, "e8": -6, "d4": 4, "b4": 1, "d7": -2, "g4": -1}, "d4", "d4d7", 10),
    ("Dame", {"h1": 6, "h8": -6, "d4": 5, "b6": 1, "f6": -1}, "d4", "d4h4", 23),
    ("Roi", {"e4": 6, "a5": -4, "h8": -6}, "e4", "e4d4", 5),
]
SPECIAUX = [  # (nom, coups avant, coup étudié)
    ("Prise (pion)", ["e2e4", "d7d5"], "e4d5"),
    ("Promotion", ["a2a4", "b7b5", "a4b5", "a7a6", "b5a6", "g8f6", "a6a7", "h7h6"], "a7b8q"),
    ("Prise en passant", ["e2e4", "a7a6", "e4e5", "d7d5"], "e5d6"),
    ("Petit roque", ["g1f3", "g8f6", "e2e4", "e7e5", "f1c4", "f8c5"], "e1g1"),
]


def ligne_piece(nom, g, mv):
    """Ligne du tableau pièce par pièce : coup, coups légaux de la pièce, matrice, ligne réduite, plan."""
    f, t, promo, ec, also = mv
    b = g.board.reshape(64)
    u = to_uci(mv)
    coup = f"{u[:2]}{'x' if b[t] or ec is not None else '-'}{u[2:4]}" + ("=D" if promo == 5 else "")
    legaux = sum(x[0] == f for x in g.legal_moves())
    pseudo = sum(x[0] == f for x in g.pseudo_legal())
    p = plan_de(f, t, abs(int(b[f])), g.turn, also)
    m6 = reduced.pack([mv])
    assert np.array_equal(reduced.apply_moves(reduced.extend(g.board), m6)[0, :64],
                          move_matrix(f, t, promo=promo, extra_clear=ec, also=also) @ b), "forme réduite = T b"
    compte = str(legaux) if legaux == pseudo else f"{legaux} sur {pseudo}"
    return (f"{nom} & {coup} & {compte} & ${ecriture(mv)}$ & $({', '.join(map(str, m6[0]))})$ & "
            f"{p} ({PLANS_NOMS[p]})")


def pieces():
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 6.6))
    lignes = []
    for ax, (nom, pos, case, uci, attendu) in zip(axes.flat, PIECES):
        g = Game(position(pos), turn=WHITE, castling="")
        f = idx(case)
        legaux = [m for m in g.legal_moves() if m[0] == f]
        assert len(legaux) == attendu, (nom, len(legaux))
        dest = np.zeros((8, 8), bool)
        for m in legaux:
            dest[m[1] // 8, m[1] % 8] = True
        pseudo = piece_moves(g.board, f // 8, f % 8)
        interdites = {8 * i + j: "#d6453d" for i, j in zip(*np.nonzero(pseudo & ~dest))}
        n_pseudo = sum(m[0] == f for m in g.pseudo_legal())
        titre = f"{nom} : {len(legaux)} coups légaux" + (f" sur {n_pseudo}" if n_pseudo != len(legaux) else "")
        board(ax, g.board, titre, mask=dest, colors=interdites, size=14)
        lignes.append(ligne_piece(nom, g, find(g, uci)))
    fig.tight_layout()
    save(fig, "pieces")
    lignes.append("\\midrule")
    for nom, avant, uci in SPECIAUX:
        g = play(*avant)
        lignes.append(ligne_piece(nom, g, find(g, uci)))
    write("tab_pieces", "\\begin{tabular}{llllll}\n\\toprule\nPièce ou coup & Exemple & Coups légaux & Matrice $T$ & "
          "Ligne $(f, t, k, c, f', t')$ & Plan\\\\\n\\midrule\n"
          + "\\\\\n".join(lignes).replace("\\\\\n\\midrule\\\\", "\\\\\n\\midrule") + "\\\\\n\\bottomrule\n\\end{tabular}")


def glisseur():
    b = position({"d4": 4, "b4": 1, "d7": -2, "g4": -1, "e1": 6, "e8": -6})
    pos, empty = b == 4, b == 0
    step = {}
    for dr, dc in ORTHO_DIRS:
        front = shift(pos, dr, dc)
        for k in range(1, 8):
            for i, j in zip(*np.nonzero(front)):
                step.setdefault(8 * i + j, k)
            front = shift(front & empty, dr, dc)
    acc = ray_attacks(pos, empty, ORTHO_DIRS)
    final = piece_moves(b, idx("d4") // 8, idx("d4") % 8)
    assert np.array_equal(final, acc & (empty | (b < 0))), "coups = A ∧ (vide ∨ adverse)"
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.4))
    board(ax[0], b, "Étape où le front atteint chaque case", labels={s: str(k) for s, k in step.items()},
          colors={s: C[0] for s in step})
    board(ax[1], b, "$A$ : rayons avant filtrage", mask=acc)
    board(ax[2], b, "$A \\wedge (\\mathrm{vide} \\vee \\mathrm{adverse})$ : coups", mask=final)
    save(fig, "glisseur")


def echec():
    g = play("e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6", "h5f7")
    b = g.board
    att = attacked_by(b, WHITE)
    king = b == -KING
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.3))
    board(ax[0], b, "Après 4.Dxf7, mat")
    grid(ax[1], att.astype(int), "$\\mathrm{att}_{\\text{blancs}}$ : cases attaquées", hi=ones(C[1] + "55"))
    grid(ax[2], king.astype(int), "$[B = -6]$ : le roi noir", hi=ones(C[0] + "66"))
    grid(ax[3], (att & king).astype(int), "Produit élément par élément", hi=ones("#d6453d88"))
    save(fig, "echec")
    assert in_check(b, -1) and g.status() == "checkmate"
    k = np.zeros((8, 8), bool)
    k[tuple(np.argwhere(king)[0])] = True
    fuites = step_attacks(k, KING_DIRS) & ~(b < 0) & ~att
    write("echec", f"la somme du produit vaut {int((att & king).sum())}, le roi n'a "
          f"{'aucune' if not fuites.any() else int(fuites.sum())} case de fuite, et \\code{{status()}} "
          f"renvoie \\code{{{g.status()}}}")


COUPS = [  # (clé, coups avant, coup étudié) : le coup simple, puis les cas particuliers
    ("pion", [], "e2e4"),
    ("prise", ["e2e4", "d7d5"], "e4d5"),
    ("promotion", ["a2a4", "b7b5", "a4b5", "a7a6", "b5a6", "g8f6", "a6a7", "h7h6"], "a7b8q"),
    ("enpassant", ["e2e4", "a7a6", "e4e5", "d7d5"], "e5d6"),
    ("roque", ["g1f3", "g8f6", "e2e4", "e7e5", "f1c4", "f8c5"], "e1g1"),
]


def coup(key, before, uci):
    g = play(*before)
    mv = find(g, uci)
    f, t, promo, ec, also = mv
    b = g.board.copy()
    T = move_matrix(f, t, promo=promo, extra_clear=ec, also=also)
    flat = b.reshape(64)
    after = T @ flat
    assert np.array_equal(after.reshape(8, 8), play(uci, g=play(*before)).board), "T b = coup joué par le moteur"
    R = reverse_matrix(T)
    Sq = sorted({f, t} | ({ec} if ec is not None else set()) | set(also or ()))
    if key == "pion":
        M = piece_moves(b, f // 8, f % 8, g.ep_square)
        fig, ax = plt.subplots(1, 4, figsize=(12.5, 3.3), gridspec_kw=dict(width_ratios=[1, .95, 1, 1.1]))
        board(ax[0], b, "Avant : $B$ et destinations", mask=M, arrow=(f, t), size=14)
        grid(ax[1], M.astype(int), "Masque $M$ du pion", hi=ones(C[0] + "55"), size=6)
        board(ax[2], after.reshape(8, 8), "Après : $B' = \\mathrm{mat}(T\\,b)$", size=14)
        big(ax[3], T, Sq, "$T\\in\\mathbb{Z}^{64\\times64}$")
        save(fig, "coup_pion")
    rb = (R @ after)[Sq]
    ret = ("$R$ rend $b_S$ sans perte" if np.array_equal(rb, flat[Sq])
           else "$R$ ne rend pas la pièce prise, dont la valeur est perdue")
    fn = (lambda x: str(int(x)) if float(x).is_integer() else f"\\tfrac{{1}}{{{int(round(1 / x))}}}")
    write("coup_" + key,
          f"\\[ S = ({', '.join(f'{name(i)}={i}' for i in Sq)}),\\quad T_S = {pm(T[np.ix_(Sq, Sq)])},\\quad "
          f"b_S = {pm(flat[Sq].reshape(-1, 1))}\\;\\longmapsto\\; (Tb)_S = {pm(after[Sq].reshape(-1, 1))} \\]\n"
          f"\\[ R_S = {pm(R[np.ix_(Sq, Sq)], fn)},\\qquad (R\\,b')_S = {pm(rb.reshape(-1, 1))} \\]\n"
          f"Ici, {ret}. La matrice $T = {ecriture(mv)}$ est de rang {np.linalg.matrix_rank(T.astype(float))} sur 64.")


def composition():
    ucis = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5c6", "d7c6"]
    g = Game()
    src, coef = reduced.identity()
    G = np.eye(64, dtype=np.int64)
    b0 = g.board.reshape(64).copy()
    for u in ucis:
        mv = find(g, u)
        G = move_matrix(mv[0], mv[1], promo=mv[2], extra_clear=mv[3], also=mv[4]) @ G
        src, coef = reduced.compose(src, coef, reduced.pack([mv]))
        g.push(mv)
    assert np.array_equal(reduced.to_dense(src[0], coef[0]), G), "étiquettes (src, coef) = produit des T"
    assert np.array_equal(G @ b0, g.board.reshape(64))
    src, coef = src[0], coef[0]
    lab, col = {}, {}
    for i in range(64):
        if coef[i] == 0:
            lab[i], col[i] = "0", "#d6453d"
        elif src[i] != i:
            lab[i], col[i] = "←" + name(src[i]), C[0]
    perdues = [name(j) for j in range(64) if not G[:, j].any() and b0[j]]
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.9), gridspec_kw=dict(width_ratios=[1, 1.05]))
    board(ax[0], g.board, "Après 4…dxc6 : étiquettes de $G$", labels=lab, colors=col)
    big(ax[1], G, [i for i in range(64) if i in lab], "$G = T_8 \\cdots T_1$")
    save(fig, "composition")
    write("composition", f"$G$ est de rang {np.linalg.matrix_rank(G.astype(float))} sur 64. Ses lignes nulles sont les "
          f"cases vidées ({', '.join(name(i) for i in range(64) if coef[i] == 0)}). Ses colonnes nulles qui portaient "
          f"une pièce au départ sont {' et '.join(perdues)}, les deux pièces prises")


def retro():
    b = position({"h1": 6, "h8": -6, "e5": 2, "a7": -1})
    pre = predecessors(b, WHITE)
    from_d3 = [(p, m) for p, m in pre if m[0] == idx("d3")]
    noms = {-1: "un pion", -2: "un cavalier", -3: "un fou", -4: "une tour", -5: "une dame"}
    fig, ax = plt.subplots(1, len(from_d3) + 1, figsize=(2.0 * (len(from_d3) + 1), 2.5))
    board(ax[0], b, "$b$ : les blancs viennent\nde jouer un cavalier en e5", size=11, coords=False,
          colors={idx("e5"): C[1]})
    for a, (p, m) in zip(ax[1:], from_d3):
        c = int(p[idx("e5") // 8, idx("e5") % 8])
        board(a, p, f"$c = {c}$ : il a pris\n{noms[c]}" if c else "$c = 0$ : sans prise", size=11,
              coords=False, colors={idx("d3"): C[0], idx("e5"): "#d6453d" if c else None}, arrow=(m[0], m[1]))
        q = Game(p, turn=WHITE, castling="")
        q.push(find(q, to_uci(m)))
        assert np.array_equal(q.board, b), "chaque prédécesseur redonne b"
    fig.tight_layout()
    save(fig, "retro")
    orig = sorted({name(m[0]) for _, m in pre})
    write("retro", f"le moteur trouve {len(pre)} prédécesseurs légaux à un demi-coup, issus de {len(orig)} cases "
          f"d'origine ({', '.join(orig)}), dont {len(from_d3)} depuis d3")


def cimetiere():
    g = play("e2e4", "d7d5")
    mv = find(g, "e4d5")
    T, _ = extended_matrix(mv, g.board.reshape(64), 64)
    Sq = [mv[0], mv[1], 64]
    x = np.zeros(94, int)
    x[:64] = g.board.reshape(64)
    y = (T @ x).astype(int)
    assert np.array_equal(np.linalg.inv(T), T.T), "coup monomial : inverse = transposée"
    write("cimetiere", f"\\tilde T_S = {pm(T[np.ix_(Sq, Sq)])},\\quad x_S = {pm(x[Sq].reshape(-1, 1))}"
          f"\\;\\longmapsto\\; (\\tilde T x)_S = {pm(y[Sq].reshape(-1, 1))},\\quad \\det \\tilde T = "
          f"{round(np.linalg.det(T)):+d}")


def etouffe():
    X = position({"f8": -4, "h8": -6, "g7": -1, "h7": -1, "e6": 5, "h6": 2, "g1": 6})
    path, _ = impose(Game(X.copy(), 1, ""), is_smothered_mate, max_plies=3)
    g = Game(X.copy(), 1, "")
    etats = [(g.board.copy(), "Départ, trait aux blancs", None)]
    for u in path:
        mv = find(g, u)
        g.push(mv)
        etats.append((g.board.copy(), u, (mv[0], mv[1])))
    assert is_smothered_mate(g)
    fig, ax = plt.subplots(1, len(etats), figsize=(2.6 * len(etats), 2.9))
    for a, (b, t, arr) in zip(ax, etats):
        board(a, b, t, arrow=arr, size=12)
    ax[-1].set_title(path[-1] + " : mat étouffé", fontsize=8)
    save(fig, "etouffe")
    write("etouffe", ", ".join(f"\\code{{{u}}}" for u in path))


# ----------------------------------------------------------------------------------------------- GPU

def lots():
    g = Game()
    ucis = ["e2e4", "d2d4", "g1f3", "b1c3"]
    m = reduced.pack([find(g, u) for u in ucis])
    par = reduced.extend(g.board)
    kids = reduced.apply_moves(np.repeat(par, len(m), 0), m)
    for u, k in zip(ucis, kids):
        assert np.array_equal(k[:64].reshape(8, 8), play(u).board)
    c0 = 32  # les rangées 8 à 5 ne changent pas : on montre a4..h1 et la sentinelle
    rows = np.vstack([par, kids])[:, c0:]
    fig, ax = plt.subplots(figsize=(8.5, 1.9))
    n, w = rows.shape
    for i in range(n):
        for j in range(w):
            v = rows[i, j]
            changed = i > 0 and v != par[0, c0 + j]
            fc = "#f3f2ee" if j == w - 1 else (POS if v > 0 else NEG if v < 0 else "white")
            ax.add_patch(plt.Rectangle((j, n - 1 - i), 1, 1, fc=fc, ec=C[1] if changed else GRID,
                                       lw=1.4 if changed else .4, zorder=3 if changed else 1))
            if v:
                ax.text(j + .5, n - 1 - i + .5, str(v), ha="center", va="center", fontsize=6)
    ax.set_xlim(0, w), ax.set_ylim(0, n), ax.set_aspect("equal")
    ax.set_yticks(np.arange(n) + .5, [f"fils {u}" for u in ucis[::-1]] + ["parent"], fontsize=6)
    ax.set_xticks([i + .5 for i in range(w)], [name(c0 + i) for i in range(w - 1)] + ["NONE"], fontsize=5.5,
                  rotation=90)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "lots")
    write("lots", "\\texttt{coups} = " + pm(m))


def plans():
    g = play("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6")
    B, cr, ep = ge.from_game(g, DEV)
    mask = ge.pseudo_planes(B, cr, ep, g.turn)[0]
    _, mv, *_ = ge.expand(B, cr, ep, g.turn)
    assert sorted(to_uci(ge.to_move(x)) for x in mv.tolist()) == sorted(to_uci(x) for x in g.legal_moves())
    offs = ge.plane_offsets(WHITE)
    choix = [PLANS_NOMS.index(x) for x in ("P1", "P2", "C3", "NE2", "N1", "O-O")]
    fig = plt.figure(figsize=(11, 5.3))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.05])
    for k, p in enumerate(choix):
        a = fig.add_subplot(gs[0, k])
        m = mask[p].view(8, 8).numpy()
        dr, dc = offs[p]
        arrows = [(8 * i + j, 8 * (i + dr) + j + dc) for i, j in zip(*np.nonzero(m))]
        board(a, g.board, f"plan {p} « {PLANS_NOMS[p]} »\ndécalage $({dr:+d},{dc:+d})$", mask=m, size=10,
              coords=False, arrow=arrows[0] if arrows else None)
    a = fig.add_subplot(gs[1, :])
    cnt = mask.sum(1).numpy()
    a.bar(range(70), cnt, color=[C[0]] * 56 + [C[2]] * 8 + [C[1]] * 4 + [MUTED] * 2, width=.8)
    a.set_xticks(range(70), PLANS_NOMS, rotation=90, fontsize=5)
    a.set_ylabel("cases de départ actives")
    a.spines[["top", "right"]].set_visible(False)
    a.set_xlim(-1, 70)
    for x0, x1, t, c in ((0, 55, "56 plans de rayons : 8 directions × 7 distances", C[0]),
                         (56, 63, "8 sauts", C[2]), (64, 67, "4 pions", C[1]), (68, 69, "2 roques", MUTED)):
        a.text((x0 + x1) / 2, cnt.max() + .6, t, ha="center", fontsize=6.5, color=c)
    a.set_ylim(0, cnt.max() + 1.6)
    fig.tight_layout()
    save(fig, "plans")
    nz = mask.nonzero().tolist()
    ex = [(p, f, f + 8 * offs[p][0] + offs[p][1]) for p, f in nz[:: max(1, len(nz) // 5)][:5]]
    write("plans_decode",
          "\\begin{tabular}{rlrlrl}\\toprule plan $p$ & nom & départ $f$ & case & $t = f + \\delta_p$ & coup\\\\"
          "\\midrule\n" + "\\\\\n".join(f"{p} & {PLANS_NOMS[p]} & {f} & {name(f)} & {t} & {name(f)}-{name(t)}"
                                       for p, f, t in ex) + "\\\\\\bottomrule\\end{tabular}")
    write("plans_total", f"{int(cnt.sum())} coups pseudo-légaux" + (", tous légaux" if len(mv) == int(cnt.sum())
                                                                    else f", dont {len(mv)} légaux"))


def vue_roi():
    geo = ge._consts(DEV)[3]
    k = idx("e4")
    cols, n = {}, {}
    leg = (("pw", VIOLET, "pions"), ("kg", C[1], "voisins"), ("kn", C[2], "sauts"), ("rays", C[0], "rayons"))
    for key, c, _ in leg:
        t = geo[key][1] if key == "pw" else geo[key]
        s = [x for x in t[k].tolist() if x < 64]
        n[key] = t.shape[1]
        for x in s:
            cols.setdefault(x, c)
    fig, ax = plt.subplots(figsize=(3.4, 3.5))
    board(ax, position({"e4": KING}), "Cases lues pour le roi en e4", colors=cols)
    ax.legend(handles=[matplotlib.patches.Patch(color=c, alpha=.75, label=t) for _, c, t in leg], ncol=4,
              fontsize=6, loc="upper center", bbox_to_anchor=(.5, -.06), handlelength=1)
    save(fig, "vue_roi")
    write("vue_roi", f"{n['rays']} indices de rayons, {n['kn']} sauts de cavalier, {n['kg']} voisins et {n['pw']} "
          f"cases de pion, soit {sum(n.values())} lectures par plateau")


def bitboard():
    g = Game()
    m = (g.board == 1).reshape(64)
    bb = sum(1 << i for i in range(64) if m[i])
    push = (bb >> 8) & ~sum(1 << i for i in range(64) if g.board.reshape(64)[i] != 0)
    assert push == sum(1 << i for i in range(64) if shift(g.board == 1, -1, 0).reshape(64)[i])
    write("bitboard", f"\\texttt{{pions}} = \\texttt{{0x{bb:016X}}},\\qquad "
          f"(\\texttt{{pions}} \\gg 8)\\ \\&\\ \\lnot\\,\\texttt{{occ}} = \\texttt{{0x{push:016X}}}")


def passes():
    """Les formes des tenseurs le long de expand_torch sur un vrai lot, et les trois passes du noyau."""
    g = play("e2e4", "e7e5")
    B, cr, ep = ge.from_game(g, DEV)
    _, _, B1, cr1, ep1 = ge.expand(B, cr, ep, WHITE)  # lot : les positions après le deuxième coup blanc
    n = len(B1)
    _, m, _ = ge.decode(ge.pseudo_planes(B1, cr1, ep1, -1), B1, ep1, -1)
    parent, coups, *_ = ge.expand_torch(B1, cr1, ep1, -1)
    cnt = torch.bincount(parent, minlength=n)
    off = cnt.cumsum(0) - cnt
    assert all(ge.expand(B1[i:i + 1], cr1[i:i + 1], ep1[i:i + 1], -1, count_only=True) == int(cnt[i]) for i in range(n))
    fig, ax = plt.subplots(2, 1, figsize=(9.5, 3.4), gridspec_kw=dict(height_ratios=[1.5, 1]))
    ax[0].bar(range(n), cnt.tolist(), color=C[0], width=.8)
    for i, v in enumerate(cnt.tolist()):
        ax[0].text(i, v + .4, str(v), ha="center", fontsize=5.5)
    ax[0].set_ylabel("fils par parent"), ax[0].set_xlim(-.7, n - .3), ax[0].set_ylim(0, int(cnt.max()) + 5)
    ax[0].set_xticks(range(n), range(n), fontsize=5.5)
    ax[0].set_title("Passe 1 : chaque fil d'exécution compte les coups légaux de sa position", fontsize=8)
    ax[0].spines[["top", "right"]].set_visible(False)
    for i in range(n):
        ax[1].add_patch(plt.Rectangle((int(off[i]), 0), int(cnt[i]), 1, fc=C[i % 2] + "aa", ec="white", lw=.4))
        if i % 4 == 0:
            ax[1].text(int(off[i]), 1.08, str(int(off[i])), fontsize=5.5, ha="center")
    ax[1].set_xlim(0, int(cnt.sum())), ax[1].set_ylim(0, 1.5), ax[1].set_yticks([])
    ax[1].set_xlabel("Passes 2 et 3 : la somme cumulée donne à chaque position la place de ses fils")
    for s in ("top", "right", "left"):
        ax[1].spines[s].set_visible(False)
    fig.tight_layout()
    save(fig, "passes")
    write("formes", "\\begin{tabular}{llr}\\toprule étape & objet & forme\\\\\\midrule\n"
          f"entrée & plateaux, droits de roque, cases de prise en passant & $({n}, 65)$, $({n}, 4)$, $({n})$\\\\\n"
          f"\\code{{pseudo\\_planes}} & masque des 70 plans & $({n}, 70, 64)$\\\\\n"
          f"\\code{{decode}} & parent et coup pseudo-légal & $({len(m)})$, $({len(m)}, 6)$\\\\\n"
          f"\\code{{apply\\_moves}} & plateaux candidats & $({len(m)}, 65)$\\\\\n"
          f"\\code{{in\\_check}} & légalité & $({len(m)})$, dont {len(coups)} vrais\\\\\n"
          f"sortie & fils légaux & $({len(coups)}, 65)$\\\\\\bottomrule\\end{{tabular}}")
    write("passes", f"{n} positions, de {int(cnt.min())} à {int(cnt.max())} fils chacune, {int(cnt.sum())} fils au total")


# ----------------------------------------------------------------------------------------------- recherche

FEUILLES = [[3, 12, 8], [2, 4, 6], [14, 5, 2]]


def alphabeta(tree, ordre):
    """Alpha-bêta d'un arbre MAX → MIN → feuilles ; renvoie la valeur et les feuilles lues (i, j)."""
    lues, alpha = [], -math.inf
    for i in range(len(tree)):
        beta = math.inf
        for j in ordre(i):
            lues.append((i, j))
            beta = min(beta, tree[i][j])
            if beta <= alpha:
                break
        alpha = max(alpha, beta)
    return alpha, lues


def trie(i):
    return sorted(range(3), key=lambda j: FEUILLES[i][j])


def arbre():
    full = [(i, j) for i in range(3) for j in range(3)]
    v_ab, ab = alphabeta(FEUILLES, lambda i: range(3))
    v_tri, tri = alphabeta(FEUILLES, trie)
    v = max(min(r) for r in FEUILLES)
    assert v == v_ab == v_tri, "l'élagage ne change pas la valeur"
    cas = [("Minimax", full, None), ("Alpha-bêta, ordre naturel", ab, None), ("Alpha-bêta, fils triés", tri, trie)]
    fig, ax = plt.subplots(1, 3, figsize=(11, 2.9))
    for a, (t, lues, ordre) in zip(ax, cas):
        a.axis("off")
        a.set_xlim(-.6, 8.6), a.set_ylim(-.5, 2.5)
        a.set_title(f"{t} : {len(lues)} feuilles lues", fontsize=8)
        a.plot(4, 2.1, "o", ms=14, color=C[0])
        a.text(4, 2.1, str(v), ha="center", va="center", color="white", fontsize=8, weight="bold")
        a.text(4.45, 2.3, "MAX", fontsize=6, color=MUTED)
        for i in range(3):
            xi = 1 + 3 * i
            seen = [j for (ii, j) in lues if ii == i]
            val = min(FEUILLES[i][j] for j in seen)
            exact = len(seen) == 3
            a.plot([4, xi], [1.85, 1.3], color=INK, lw=.8)
            a.add_patch(plt.Rectangle((xi - .3, .95), .6, .4, fc=C[1] if exact else "white", ec=C[1]))
            a.text(xi, 1.15, str(val) if exact else f"≤{val}", ha="center", va="center", fontsize=7.5,
                   color="white" if exact else INK)
            for r, j in enumerate(list(ordre(i)) if ordre else range(3)):
                xj = xi - .9 + .9 * r
                lu = (i, j) in lues
                a.plot([xi, xj], [.95, .35], color=INK if lu else "#bdbbb5", lw=.8, ls="-" if lu else "--")
                a.add_patch(plt.Rectangle((xj - .22, .0), .44, .35, fc="#f3f2ee" if lu else "white",
                                          ec=INK if lu else "#bdbbb5", lw=.6))
                a.text(xj, .17, str(FEUILLES[i][j]), ha="center", va="center", fontsize=7,
                       color=INK if lu else "#bdbbb5")
        a.text(-.5, 1.15, "MIN", fontsize=6, color=MUTED)
    save(fig, "arbre")
    ell = [x for r in FEUILLES for x in r]
    A = [["0" if k // 3 == i else "-\\infty" for k in range(9)] for i in range(3)]
    v1 = [max(-x for x in r) for r in FEUILLES]
    write("maxplus_A", f"A_1 = {pm(A, str)}")
    write("maxplus", f"(-\\ell)^{{\\top}} = ({', '.join(str(-x) for x in ell)}) \\\\ "
          f"v_1 = A_1 \\otimes (-\\ell) = ({', '.join(map(str, v1))})^{{\\top}},\\quad "
          f"v_0 = A_0 \\otimes (-v_1) = {max(-x for x in v1)}")


def intervalles():
    """[L, U] des trois fils de la racine quand les feuilles sont révélées dans l'ordre de l'alpha-bêta."""
    lo, hi = 0, 15
    _, nat = alphabeta(FEUILLES, lambda i: range(3))
    _, tri = alphabeta(FEUILLES, trie)
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.7), sharey=True)
    decs = []
    for ax, (titre, ordre) in zip(axes, (("ordre naturel", nat), ("fils triés", tri))):
        n = len(ordre) + 1
        L, U = np.zeros((n, 3)), np.zeros((n, 3))
        for s in range(n):
            vu = set(ordre[:s])
            for i in range(3):
                L[s, i] = min(FEUILLES[i][j] if (i, j) in vu else lo for j in range(3))
                U[s, i] = min(FEUILLES[i][j] if (i, j) in vu else hi for j in range(3))
        dec = next(s for s in range(n) if L[s, 0] >= max(U[s, 1], U[s, 2]))
        assert dec == len(ordre), "le critère est atteint quand l'alpha-bêta s'arrête"
        decs.append(dec)
        for i in range(3):
            x = np.arange(n) + (i - 1) * .2
            ax.vlines(x, L[:, i], U[:, i], color=C[i], lw=4, alpha=.85, label=f"fils {i + 1} : $[L_{i + 1}, U_{i + 1}]$")
            ax.plot(x, L[:, i], "_", color=C[i], ms=7, mew=2), ax.plot(x, U[:, i], "_", color=C[i], ms=7, mew=2)
        ax.axvline(dec, color=MUTED, lw=.8, ls="--")
        ax.text(dec - .15, 15.6, f"décidé après {dec} feuilles", fontsize=6.5, color=MUTED, ha="right")
        ax.set_xticks(range(n), ["0"] + [f"{FEUILLES[i][j]}" for i, j in ordre], fontsize=6.5)
        ax.set_xlabel(f"feuilles lues ({titre}) : valeur de la feuille")
        ax.set_ylim(-.8, 17), ax.spines[["top", "right"]].set_visible(False), ax.grid(axis="y", color=GRID, lw=.6)
    axes[0].set_ylabel("valeur")
    axes[1].legend(fontsize=6.5, loc="center right")
    save(fig, "intervalles")
    write("decision", f"{decs[0]} feuilles dans l'ordre naturel et {decs[1]} avec les fils triés")


def vagues():
    rangs = 16
    schemas = [("adaptatif, petit lot (0,)", (0,)), ("ybw (0, 1)", (0, 1)), ("hybride (0, 1, 4)", (0, 1, 4)),
               ("1-2-4 (0, 1, 3, 7, 15)", (0, 1, 3, 7, 15, 31))]
    fig, ax = plt.subplots(figsize=(8, 2.2))
    pal = [C[0], C[1], C[2], VIOLET, MUTED, INK]
    for r, (_, w) in enumerate(schemas):
        bornes = list(w) + [1 << 30]
        for k in range(rangs):
            v = max(i for i, b in enumerate(bornes) if k >= b)
            ax.add_patch(plt.Rectangle((k, len(schemas) - 1 - r), .92, .8, fc=pal[v], alpha=.85))
            ax.text(k + .46, len(schemas) - 1 - r + .4, str(v + 1), ha="center", va="center", fontsize=6, color="white")
    ax.set_xlim(0, rangs), ax.set_ylim(0, len(schemas))
    ax.set_yticks(np.arange(len(schemas)) + .4, [n for n, _ in schemas][::-1], fontsize=7)
    ax.set_xticks(np.arange(rangs) + .46, range(rangs), fontsize=6)
    ax.set_xlabel("rang du fils après tri (0 = meilleur candidat) ; chiffre = numéro de vague")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "vagues")


# ----------------------------------------------------------------------------------------------- code

MODULES = [  # (fichier, rôle, couche)
    ("engine.py", "Référence : masques par décalages, matrices $T$ denses, \\code{Game}, nulles", "numpy"),
    ("reduced.py", "Forme réduite : plateaux $(N, 65)$, coups $(N, 6)$, étiquettes de $G$", "numpy"),
    ("reduced_gpu.py", "La même forme réduite en PyTorch, masques d'attaque par lots", "torch"),
    ("gpu_engine.py", "70 plans, décodage, \\code{expand}, \\code{perft}, évaluation, \\code{Searcher}", "torch"),
    ("gpu_kernels.py", "Noyau CUDA fusionné : coups légaux en bitboards, un fil par position", "CUDA"),
    ("retro.py", "Relation arrière, prédécesseurs, rencontre au milieu, prédicats de mat", "numpy"),
    ("impose.py", "Synthèse des buts et imposition d'une condition finale", "numpy"),
    ("invert_full_game.py", "Espace à 94 dimensions, inversion d'une partie entière", "numpy"),
    ("validate.py", "Comparaison des coups légaux et des nulles avec \\code{python-chess}", "outil"),
    ("bench_gpu.py", "Perft sur GPU contre \\code{go perft} de Stockfish", "outil"),
    ("match.py", "Matchs contre Stockfish bridé, pendule, journal par coup", "outil"),
    ("duel.py", "Duel apparié entre deux réglages, écart d'Elo et intervalle", "outil"),
    ("analyse.py", "Évaluation Stockfish de chaque coup, filtre de qualité", "outil"),
    ("webapp.py", "Interface web : parties, matrices $T$ et $G$, retour arrière", "outil"),
]


def architecture():
    src = os.path.join(ROOT, "src", "matrix_chess")
    noms = [m for m, _, _ in MODULES]
    deps, lignes = {}, {}
    for m in noms:
        txt = open(os.path.join(src, m)).read()
        lignes[m] = txt.count("\n")
        deps[m] = sorted({n for n in noms if n != m and (f"from .{n[:-3]} import" in txt or f"import {n[:-3]}" in txt)})
    pos = {"engine.py": (6, 3), "reduced.py": (1.2, 2), "reduced_gpu.py": (3.6, 2), "gpu_kernels.py": (6, 2),
           "retro.py": (8.4, 2), "invert_full_game.py": (10.8, 2), "webapp.py": (1.2, 1), "gpu_engine.py": (4.8, 1),
           "impose.py": (8.4, 1), "validate.py": (10.8, 1), "bench_gpu.py": (1.2, 0), "match.py": (3.6, 0),
           "duel.py": (6, 0), "analyse.py": (8.4, 0)}
    teinte = {"numpy": C[0], "torch": C[1], "CUDA": VIOLET, "outil": MUTED}
    fig, ax = plt.subplots(figsize=(10.5, 3.6))
    for m, (x, y) in pos.items():
        for d in deps[m]:
            if d in ("engine.py", "validate.py"):  # tout en dépend : dit dans la légende, pas tracé
                continue
            x2, y2 = pos[d]
            ax.annotate("", xy=(x2 + (1.05 if y2 == y else 0), y2 - .2 if y2 > y else y2 + .2 if y2 < y else y2),
                        xytext=(x - (1.05 if y2 == y else 0), y + .2 if y2 > y else y - .2 if y2 < y else y),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1, shrinkA=0, shrinkB=0))
    for m, _, couche in MODULES:
        x, y = pos[m]
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x - 1.05, y - .2), 2.1, .4, boxstyle="round,pad=0.02",
                                                       fc="white", ec=teinte[couche], lw=1.4, zorder=3))
        ax.text(x, y, m, ha="center", va="center", fontsize=7.5, family="DejaVu Sans Mono", zorder=4)
    ax.legend(handles=[matplotlib.patches.Patch(fc="white", ec=c, lw=1.4, label=t) for t, c in
                       (("référence numpy", C[0]), ("PyTorch", C[1]), ("CUDA", VIOLET), ("outils de mesure", MUTED))],
              ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(.5, 1.08))
    ax.set_xlim(-.2, 12.2), ax.set_ylim(-.4, 3.5), ax.axis("off")
    save(fig, "architecture")
    write("modules", "\\begin{tabular}{l r >{\\raggedright\\arraybackslash}p{6.9cm} "
          ">{\\raggedright\\arraybackslash}p{3.3cm}}\n\\toprule\nModule & Lignes & Rôle & Importe\\\\\n\\midrule\n"
          + "\\\\\n".join(
              f"\\code{{{m.replace('_', chr(92) + '_')}}} & {lignes[m]} & {role} & "
              f"{', '.join(chr(92) + 'code{' + d[:-3].replace('_', chr(92) + '_') + '}' for d in deps[m]) or 'aucun'}"
              for m, role, _ in MODULES) + "\\\\\n\\bottomrule\n\\end{tabular}")
    write("lignes_total", milliers(sum(lignes.values())))


# ----------------------------------------------------------------------------------------------- résultats

def perft():
    """Valeurs de référence recalculées sur processeur (contrôle) et débit mesuré sur GPU (résultat)."""
    B, cr, ep = ge.from_game(Game(), DEV)
    ref = [20, 400, 8902, 197281, 4865609]  # chessprogramming.org, « Perft Results »
    n = [ge.perft(B, cr, ep, WHITE, d) for d in range(1, 6)]
    assert n == ref, "perft de référence"
    write("perft_ref", ", ".join(milliers(v) for v in n))
    p = lire("2026-11-24_increment1-gpu", "donnees", "perft_gpu.csv")
    lab, vals, cs = [], [], []
    for r in p:
        lab += [f"{r['position']}, GPU", f"{r['position']}, Stockfish"]
        vals += [float(r["gpu_nps"]), float(r["sf_nps"])]
        cs += [C[0], C[1]]
    fig, ax = plt.subplots(figsize=(6.5, 2.1))
    ax.barh(range(len(vals)), vals, color=cs)
    ax.set_xscale("log"), ax.invert_yaxis()
    ax.set_yticks(range(len(vals)), lab, fontsize=7)
    for i, v in enumerate(vals):
        ax.text(v * 1.2, i, f"{v:.1e}".replace(".", ","), va="center", fontsize=6.5)
    ax.set_xlabel("positions par seconde, perft en profondeur 6")
    ax.set_xlim(1e7, 1e12)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "exp_debit")
    k = next(x for x in p if x["position"] == "kiwipete")
    d = next(x for x in p if x["position"] == "départ")
    write("perft", f"{fr(float(k['gpu_nps']) / float(k['sf_nps']), '.0f')}")
    write("perft_depart", f"{fr(float(d['gpu_nps']) / float(d['sf_nps']), '.0f')}")


def elo(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return -400 * math.log10(1 / p - 1)


def perf_elo(parties):
    """Elo de performance par maximum de vraisemblance (modèle logistique), et son intervalle à 95 %
    par l'information de Fisher. parties : liste de (Elo de l'adversaire, score)."""
    attendu = lambda R: sum(1 / (1 + 10 ** ((r - R) / 400)) for r, _ in parties)  # noqa: E731
    lo, hi, total = -1000.0, 5000.0, sum(s for _, s in parties)
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if attendu(mid) < total else (lo, mid)
    R = (lo + hi) / 2
    info = sum(q * (1 - q) for q in (1 / (1 + 10 ** ((r - R) / 400)) for r, _ in parties)) * (math.log(10) / 400) ** 2
    se = 1 / math.sqrt(info)
    return R, R - 1.96 * se, R + 1.96 * se


assert abs(perf_elo([(1500, .5), (1700, .5)])[0] - 1600) < 1e-6, "score moyen contre des adversaires symétriques"


def experiences():
    ab = [r for r in lire("2026-11-24_increment1-gpu", "donnees", "ab_gpu.csv")
          if r["kind"] == "profondeur" and r["pos"] == "kiwipete" and r["qdepth"] == "4"]
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 2.7))
    for s, c, lab in (("pleine", C[1], "pleine largeur"), ("ybw", C[0], "alpha-bêta YBW"),
                      ("hybride", INK, "alpha-bêta hybride"), ("1-2-4", C[2], "alpha-bêta 1-2-4")):
        rr = [r for r in ab if r["searcher"] == s]
        d = [int(r["d_or_budget"]) for r in rr]
        ax[0].plot(d, [int(r["nodes"]) for r in rr], "o-", color=c, ms=3, label=lab)
        ax[1].plot(d, [max(float(r["seconds"]), 1e-3) for r in rr], "o-", color=c, ms=3, label=lab)
    ax[0].set_yscale("log"), ax[1].set_yscale("log")
    ax[0].set_ylabel("nœuds"), ax[1].set_ylabel("secondes sur GPU")
    for a in ax:
        a.set_xlabel("profondeur"), a.spines[["top", "right"]].set_visible(False), a.grid(color=GRID, lw=.6)
    ax[0].legend(fontsize=6.5)
    ax[0].set_title("Nœuds visités", fontsize=8)
    ax[1].set_title("Temps de calcul", fontsize=8)
    save(fig, "exp_noeuds")
    plein = next(int(r["nodes"]) for r in ab if r["searcher"] == "pleine" and r["d_or_budget"] == "4")
    ybw = next(int(r["nodes"]) for r in ab if r["searcher"] == "ybw" and r["d_or_budget"] == "4")
    write("elagage", f"{milliers(plein)} nœuds en pleine largeur contre {milliers(ybw)} pour l'alpha-bêta YBW, "
          f"soit {fr(100 * ybw / plein, '.2f')}~\\%")

    s = lire("2026-11-24_increment1-gpu", "donnees", "summary.csv")
    tags = list(dict.fromkeys(r["tag"] for r in s))
    noms = {"v1-torch": "v1 PyTorch (3+0)", "v2-noyau-temps": "v2 noyau CUDA (3+0)", "v3-recursif": "v3 récursif (3+0)",
            "v4-plein-ucielo": "v4 pleine largeur (60 s + 0,6 s)", "v4-hybride-ucielo": "v4 hybride, avec le bogue",
            "v4b-hybride-ucielo-corrige": "v4b hybride corrigé (60 s + 0,6 s)",
            "v4-hybride-machine": "v4 contre Stockfish sur 30 threads"}
    fig, ax = plt.subplots(figsize=(7, 2.5))
    for k, t in enumerate(tags):
        rr = [r for r in s if r["tag"] == t]
        sc = sum(float(r["our_score"]) for r in rr)
        ax.barh(k, 100 * sc / len(rr), color=C[2] if t.startswith("v4b") else C[0])
        ax.text(100 * sc / len(rr) + 1, k, f"{sc:g}/{len(rr)}".replace(".", ","), va="center", fontsize=6.5)
    ax.set_yticks(range(len(tags)), [noms.get(t, t) for t in tags], fontsize=6.5)
    ax.invert_yaxis(), ax.set_xlim(0, 75), ax.set_xlabel("score contre Stockfish bridé, niveaux 1320 à maximum (%)")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "exp_versions")
    for t, cle in (("v4-plein-ucielo", "perf_plein"), ("v4b-hybride-ucielo-corrige", "perf_hybride")):
        parties = [(int(r["elo"]), float(r["our_score"])) for r in s if r["tag"] == t and r["elo"] != "max"]
        R, a, b = perf_elo(parties)
        write(cle, f"{milliers(round(R, -1))} [{milliers(round(a, -1))} ; {milliers(round(b, -1))}]")
    write("perf_parties", str(len(parties)))

    # pertes Stockfish du coup choisi par profondeur : agent 3, rapport de l'incrément 1 (agent3.tex)
    prof, perte = [4, 5, 6, 7, 8], [71, 57, 53, 23, 20]
    ph = lire("2026-11-24_increment2", "analyse", "phases.csv")
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 2.6))
    ax[0].plot(prof, perte, "o-", color=C[0], ms=4)
    for x, y in zip(prof, perte):
        ax[0].text(x, y + 3, f"{y} cp", ha="center", fontsize=6.5)
    ax[0].set_xlabel("profondeur de recherche"), ax[0].set_ylabel("perte moyenne du coup (cp)")
    ax[0].set_xticks(prof), ax[0].set_ylim(0, 85), ax[0].set_title("Perte selon la profondeur", fontsize=8)
    x = np.arange(len(ph))
    ax[1].bar(x - .2, [float(r["ours_perte_cp"]) for r in ph], .4, color=C[0], label="notre moteur")
    ax[1].bar(x + .2, [float(r["sf_perte_cp"]) for r in ph], .4, color=C[1], label="Stockfish bridé")
    ax[1].set_xticks(x, [r["coups"] for r in ph])
    ax[1].set_xlabel("numéro du coup"), ax[1].set_ylabel("perte moyenne (cp)")
    ax[1].set_title("Perte selon le moment de la partie", fontsize=8), ax[1].legend(fontsize=6.5)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False), a.grid(axis="y", color=GRID, lw=.6)
    save(fig, "exp_qualite")
    a, b = ph[0], ph[1]
    write("phases", f"{fr(a['ours_perte_cp'], '.0f')} centipions sur les coups {a['coups'].replace('-', ' à ')} à "
          f"{fr(b['ours_perte_cp'], '.0f')} sur les coups {b['coups'].replace('-', ' à ')}, avec "
          f"{fr(b['ours_gaffes_pct'], '.0f')}~\\% de gaffes")

    d = lire("2026-11-24_increment2", "donnees", "duel_synthese.csv")
    sc = [float(r["score_b"]) for r in d]
    xs, e, lo, hi = [], [], [], []
    for n in range(10, len(sc) + 1):
        m = mean(sc[:n])
        se = math.sqrt(sum((v - m) ** 2 for v in sc[:n]) / (n - 1) / n)
        xs.append(n), e.append(elo(m)), lo.append(elo(m - 1.96 * se)), hi.append(elo(m + 1.96 * se))
    fig, ax = plt.subplots(figsize=(6.5, 2.3))
    ax.fill_between(xs, lo, hi, color=C[0], alpha=.18, lw=0, label="intervalle à 95 %")
    ax.plot(xs, e, color=C[0], lw=1.6, label="écart d'Elo, incrément 2 − incrément 1")
    ax.axhline(0, color=MUTED, lw=.8)
    ax.set_ylim(-100, 600), ax.set_xlabel("parties jouées (10 s + 0,1 s)"), ax.set_ylabel("Elo")
    ax.legend(fontsize=6.5), ax.spines[["top", "right"]].set_visible(False), ax.grid(color=GRID, lw=.6)
    save(fig, "exp_duel")
    n, tot = len(sc), sum(sc)
    se = math.sqrt(sum((v - tot / n) ** 2 for v in sc) / (n - 1) / n)
    w, dr = sc.count(1.0), sc.count(0.5)
    write("duel", f"{fr(tot, 'g')} points sur {n} ({fr(100 * tot / n, '.1f')}~\\%), soit ${elo(tot / n):+.0f}$ Elo, "
          f"avec un intervalle de confiance à 95~\\% de [${elo(tot / n - 1.96 * se):+.0f}$ ; "
          f"${elo(tot / n + 1.96 * se):+.0f}$]")
    write("duel_vnd", f"{w} victoires, {dr} nulles et {n - w - dr} défaites")


def tables_exp():
    r = [x for x in lire("2026-11-24_increment2", "recherche", "tri_vagues_gpu.csv")
         if x["mesure"] == "profondeur" and x["d_ou_budget"] == "6"]
    variantes = ["ybw:statique", "hybride:statique", "ybw:mvv", "adaptatif:mvv", "adaptatif:historique"]
    lignes = []
    for p in dict.fromkeys(x["pos"] for x in r):
        ligne = [p]
        for v in variantes:
            m = [x for x in r if x["pos"] == p and x["variante"] == v]
            ligne.append(f"{fr(m[0]['secondes'], '.2f')}~s" if m else "--")
        lignes.append(" & ".join(ligne))
    write("tab_recherche", "\\begin{tabular}{lrrrrr}\\toprule position & YBW, statique & hybride, statique & YBW, MVV & "
          "adaptatif, MVV & adaptatif, hist.\\\\\\midrule\n" + "\\\\\n".join(lignes) + "\\\\\\bottomrule\\end{tabular}")
    lignes = []
    for f, lab in (("plein", "pleine largeur"), ("hybride-statique", "hybride, tri statique (incrément 1)"),
                   ("adaptatif-mvv", "adaptatif, tri MVV/LVA (incrément 2)")):
        rr = lire("2026-11-24_increment2", "donnees", f"filtre_{f}.csv")
        p = sorted(float(x["perte_cp"]) for x in rr)
        lignes.append(" & ".join([lab, fr(mean(p), ".1f"), fr(p[len(p) // 2], ".0f"), f"{sum(x >= 100 for x in p)}~\\%",
                                  fr(mean(float(x["profondeur"]) for x in rr), ".2f")]))
    write("tab_filtres", "\\begin{tabular}{lrrrr}\\toprule moteur & perte moyenne (cp) & médiane & $\\ge 100$~cp & "
          "profondeur\\\\\\midrule\n" + "\\\\\n".join(lignes) + "\\\\\\bottomrule\\end{tabular}")


if __name__ == "__main__":
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    for d in ("figs", "gen"):  # repartir de zéro : aucun fichier d'une version précédente ne survit
        shutil.rmtree(os.path.join(HERE, d), ignore_errors=True)
        os.makedirs(os.path.join(HERE, d))
    for f in (vue_ensemble, plateau, decalage, pieces, glisseur, echec, composition, retro, cimetiere, etouffe,
              lots, plans, vue_roi, bitboard, passes, arbre, intervalles, vagues, architecture, perft, experiences,
              tables_exp):
        f()
        print("ok", f.__name__)
    for c in COUPS:
        coup(*c)
    print("figures dans figs/, fragments dans gen/")
