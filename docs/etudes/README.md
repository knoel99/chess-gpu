# Journal des études — chess-gpu

Archive chronologique des études du projet. Chaque étude garde son dossier daté, avec son rapport
complet, ses figures et ses données d'origine, intacts. Ce journal les relie : pour chacune, la
question posée, la méthode, les chiffres clés, ce qu'elle a appris et ce qu'elle a laissé ouvert.
Les documents de théorie, qui restent des références vivantes, demeurent dans `docs/`.

| Date | Étude | Dossier | Rapport |
|---|---|---|---|
| 2026-02-15 | Phase 1 : imitation des GM par un MLP | [`2026-02-15_phase1-mlp/`](2026-02-15_phase1-mlp/) | [`results.md`](2026-02-15_phase1-mlp/results.md) |
| 2026-11-23 | Rapport sur le moteur matriciel (générateur de figures seul) | [`2026-11-23_rapport-moteur-matriciel/`](2026-11-23_rapport-moteur-matriciel/) | source LaTeX absente du dépôt |
| 2026-11-24 | Incrément 1 : moteur matriciel sur GPU, alpha-bêta par lots, matchs contre Stockfish | [`2026-11-24_increment1-gpu/`](2026-11-24_increment1-gpu/) | [`rapport_gpu.pdf`](2026-11-24_increment1-gpu/rapport_gpu.pdf) |
| 2026-11-24 | Incrément 2 : qualité coup par coup, tri des coups, vagues adaptatives, pendule, duel de 200 parties | [`2026-11-24_increment2/`](2026-11-24_increment2/) | [`rapport_inc2.pdf`](2026-11-24_increment2/rapport_inc2.pdf) |
| 2026-11-25 | Rapport de recherche : un moteur d'échecs matriciel sur GPU, du débit à la force de jeu (réécrit le 2026-12-06 au format mémoire) | [`2026-11-25_synthese/`](2026-11-25_synthese/) | [`synthese.pdf`](2026-11-25_synthese/synthese.pdf) |

Documents de théorie, par date de création : [`docs/model.md`](../model.md) et
[`docs/king_matrix.md`](../king_matrix.md) (2026-02-15), [`docs/matrix_chess.md`](../matrix_chess.md)
(2026-07-13).

---

## 2026-02-15 — Phase 1 : imitation des Grands Maîtres par un MLP

**Question.** Un réseau entraîné à imiter les coups des GM peut-il jouer correctement aux échecs ?

**Méthode.** 208 588 parties de 10 grands joueurs téléchargées depuis l'API Chess.com, soit 17,7 M
positions. Chaque position est encodée en un vecteur one-hot de 832 dimensions, et le
dictionnaire compte 1 968 coups. Un MLP à 4 couches est entraîné en 2 min 48 s sur RTX 6000.
L'évaluation se fait contre Stockfish 14 bridé à 1350 Elo, à 0,1 s par coup, en deux modes :
coup instantané, et recherche α-β à profondeur 4 avec 1 000 nœuds.

**Résultats.**
- Précision top-1 de 24,8 %, top-5 de 52,5 %.
- Mode instantané : 0,5/10, Elo estimé à environ 838.
- Mode recherche α-β : 0/10, Elo estimé à environ 950.

**Ce qu'elle a appris.** L'imitation donne des coups plausibles, mais aucun plan. Sans évaluation
fiable, l'α-β amplifie les erreurs du réseau au lieu de les corriger.

**Laissé ouvert.** Une fonction d'évaluation et une recherche dignes de ce nom. C'est ce qui a
mené au moteur matriciel.

---

## 2026-02-15 → 2026-07-13 — Théorie du moteur matriciel

- `docs/king_matrix.md` : un mouvement est un décalage de matrice ; le roi est une convolution
  3×3.
- `docs/matrix_chess.md` : toutes les règles en opérations matricielles. Chaque coup est une
  matrice $T$ telle que $b' = T\,b$, son inversion est affine, et l'analyse rétrograde passe par
  la relation $b_{prev} = R\,b + c\,e_t$.

Ces documents restent la référence de `src/matrix_chess/`.

---

## 2026-11-23 — Rapport sur le moteur matriciel

Le dépôt ne contient que le générateur de figures et d'exemples chiffrés, calculés depuis le
vrai moteur. La source LaTeX `rapport.tex` et les sorties générées n'ont jamais été commitées. Le
générateur est archivé tel quel ; il écrit `figs/` et `exemples.tex` à côté de lui.

---

## 2026-11-24 — Incrément 1 : le moteur matriciel sur GPU

**Questions.** Combien de positions une RTX PRO 6000 peut-elle simuler, et peut-on aller plus vite
que Stockfish ? Comment obtenir un équivalent de l'alpha-bêta en pur calcul matriciel, avec un
critère de convergence ?

**Méthode.** La génération des coups légaux tourne entièrement par lots sur GPU : 70 plans de
décalages, un test d'échec vu depuis le roi, `torch.compile`, puis un noyau CUDA fusionné. Une
recherche negamax pleine largeur, puis un alpha-bêta par lots (fenêtres et vagues de fils), avec
un test d'égalité stricte avec le minimax. Les matchs se jouent contre Stockfish 16 local, d'abord
en 3+0, puis dans ses conditions de calibration (60 s + 0,6 s, 1 thread, Hash 16 Mo). Trois agents
indépendants ont été consultés : algébrique, par lots, et avocat du diable. Leurs hypothèses ont
été mesurées sur GPU.

**Résultats.**

| Mesure | Valeur |
|---|---|
| Perft(6) Kiwipete | 5,1e10 nœuds/s, soit 157 fois Stockfish sur 1 thread |
| Recherche pleine largeur | 2,5e8 nœuds/s, 4 à 6 demi-coups ; 5,5/14 en conditions de calibration |
| Alpha-bêta hybride | 0,05 % des nœuds sur Kiwipete en profondeur 4 ; +2 à +3 demi-coups à temps égal ; **7,5/14**, dont 1,5/2 contre SF 2200 |
| Contre Stockfish sur toute la machine (30 threads) | débit brut à 1,3×, 7 demi-coups contre 65, 0/2 |

**Ce qu'elle a appris.**
- Le débit ne fait pas la force. L'élagage domine, et la profondeur est le facteur limitant : la
  perte Stockfish par coup passe de 71 cp en profondeur 4 à 20 cp en profondeur 8.
- Sur GPU, moins de nœuds ne veut pas dire plus rapide. Il faut des lots assez gros.
- Un bug de choix du coup racine n'a été attrapé que par les matchs. Il est désormais couvert par
  un test.

**Laissé ouvert, et repris par l'incrément 2.**
1. Un filtre de qualité déterministe.
2. Le tri des coups : killer et historique.
3. Des vagues adaptatives.
4. Une gestion du temps qui garde le résultat partiel.
5. Le refus de répétition quand on mène.
6. Des matchs statistiques de 200 parties.
7. Plus tard : une table de transposition, et le volet rétrograde sur GPU (imposer une condition
   finale comme le mat étouffé).

**Données figées.** `donnees/summary.csv` résume 70 parties, et `donnees/games.txt` contient 62
parties rejouées et vérifiées. Les coups des 8 parties v3 ont été perdus avec le disque du pod.
`ab_gpu.csv` et `perft_gpu.csv` complètent les mesures. Pour régénérer :
`python docs/etudes/2026-11-24_increment1-gpu/gen_figures.py`.

Les nouvelles mesures repartent dans `results/matrix_chess/`, écrites par `match.py`.

---

## 2026-11-24 — Incrément 2 : qualité, tri, vagues, pendule

**Questions.** Où nos coups perdent-ils de la valeur au fil des parties ? Le plan de l'incrément 1
(tri des coups, vagues adaptatives, gestion du temps, filtre de qualité) rend-il le moteur plus fort,
et de combien, statistiquement ?

**Méthode.** Trois agents Fable ont travaillé en parallèle, chacun dans une copie isolée du dépôt :
- A : analyse coup par coup par Stockfish, à la Lichess, et filtre de qualité ;
- B : tri MVV/LVA et vagues adaptatives, mis au point sur GPU ;
- C : plafond de pendule avec résultat partiel sûr, refus de la répétition et journal par coup.

Leurs travaux ont été intégrés, et 21 tests passent sur CPU et GPU. La validation s'est faite sur
une RTX PRO 6000 : filtre de qualité sur 100 positions, puis duel de 200 parties en 10 s + 0,1 s
contre l'alpha-bêta de l'incrément 1, avec ouvertures appariées et couleurs inversées.

**Résultats.**

| Mesure | Valeur |
|---|---|
| Analyse des 62 parties de l'incrément 1 | nos coups se dégradent aux coups 11 à 20 (56 cp, 5 % de gaffes) ; coup décisif au coup 10 en médiane, de nous 35 fois sur 36 |
| Tri MVV/LVA et vagues adaptatives | Gambit-Dame en profondeur 6 : de 21 s à 1,1 s ; ×1,5 à ×2 sur 4 positions sur 5 |
| Filtre de qualité, 1 s par coup | perte moyenne de 35,9 à 29,6 cp ; coups à ≥ 100 cp de 12 % à 8 % |
| **Duel de 200 parties** | **67,5 %, soit +127 Elo [+90 ; +167]** ; 96 victoires, 78 nulles, 26 défaites |

**Ce qu'elle a appris.** Le tri des coups vaut plus que le découpage en vagues. Le résultat partiel
suffit à tenir la pendule, puisqu'aucun prédicteur de coût n'est fiable. Les parties se perdent à
la sortie de l'ouverture.

**Laissé ouvert, et repris par l'incrément 3.**
1. Mesurer l'Elo contre Stockfish en conditions de calibration.
2. Renforcer le jeu aux coups 11 à 20, par l'évaluation ou un livre d'ouvertures.
3. Une table de transposition sur GPU.
4. L'élagage non exact (LMR, coup nul), validé par duel.
5. Le volet rétrograde.

**Données figées.** `donnees/` contient la synthèse des 200 parties du duel, leur analyse Stockfish
par partie et les trois filtres. Les coups des parties du duel n'ont pas été rapatriés.
`analyse/` contient l'analyse coup par coup des 62 parties de l'incrément 1, et `recherche/` les
mesures de tri et de vagues sur GPU.

---

## 2026-11-25 — Rapport de recherche : jouer aux échecs par le calcul matriciel sur GPU

Réécrit le 2026-12-06 au format d'un mémoire de recherche. L'étude est autonome : elle ne renvoie à
aucune autre étude du journal et ne traite qu'une question.

**Question.** Un moteur d'échecs dont toutes les règles sont écrites en opérations matricielles, et
qui s'exécute par lots sur GPU, peut-il convertir son débit en force de jeu ?

**Contenu.** Un rapport de 43 pages, en paragraphes de moins de 100 mots :
- les pages liminaires : page de titre, résumé et abstract sur le modèle des thèses françaises
  (titre, texte continu sans intertitre de 1 700 à 4 000 caractères, six mots clés), table des
  matières, listes des figures et des tableaux, notations et glossaire ;
- une introduction générale : contexte, problématique, objectifs, contributions et organisation ;
- six chapitres : état de l'art, formulation matricielle des règles (neuf propositions, les six
  pièces avec leur matrice et leur forme réduite à six entiers), exécution par lots sur GPU,
  recherche par lots, expérimentations et résultats, discussion ;
- une conclusion générale avec cinq perspectives, la bibliographie, et trois annexes : les preuves,
  les exemples calculés par le moteur, les données et le code.

**Ce qu'elle ajoute.** Un Elo de performance estimé par maximum de vraisemblance, environ 1 770
[1 490 ; 2 040] en pleine largeur et 2 010 [1 710 ; 2 310] avec l'alpha-bêta, sur 12 parties chacun.
La calibration de `UCI_Elo` dans Stockfish 16 (120 s plus 1 s, liste CCRL Blitz à 100 points près)
diffère de notre cadence de 60 s plus 0,6 s. Les tests ont été relancés sur processeur le
2026-12-06 : 67 réussis, 1 réservé au GPU, et 9 263 positions identiques à `python-chess`.

**Données.** Les mesures citées sont copiées dans `donnees/`, que `gen_figures.py` lit seul.

**Outils.** `gen_figures.py` calcule les figures et les exemples depuis le moteur et vérifie chaque
égalité annoncée. `controle_paragraphes.py` échoue si un paragraphe atteint 100 mots.
