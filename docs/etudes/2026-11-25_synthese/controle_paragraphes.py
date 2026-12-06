"""Contrôle de lisibilité du rapport : aucun paragraphe ne doit atteindre la limite de mots (100 par défaut).

Le texte est lu dans l'arbre pandoc du .tex, \\input compris. Chaque paragraphe, élément de liste, légende
de figure ou de tableau et paragraphe du résumé compte à part. Une formule compte pour un mot, une
citation pour aucun. Les titres, tableaux, formules isolées, blocs de code et références ne
comptent pas.

Lancer depuis la racine : python docs/etudes/2026-11-25_synthese/controle_paragraphes.py [fichier.tex] [limite]
Code de sortie 1 si un paragraphe atteint la limite.
"""

import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CONTENEURS = ("Emph", "Strong", "Underline", "SmallCaps", "Strikeout", "Superscript", "Subscript")


def mots(inlines):
    """Nombre de mots d'une liste d'éléments en ligne pandoc."""
    n = 0
    for x in inlines:
        t, c = x["t"], x.get("c")
        if t == "Str":
            n += any(ch.isalnum() for ch in c)
        elif t in ("Math", "Code"):
            n += 1
        elif t in CONTENEURS:
            n += mots(c)
        elif t in ("Quoted", "Span"):
            n += mots(c[1])
        elif t == "Link":
            n += mots(c[1])
    return n


def texte(inlines):
    """Début lisible d'un paragraphe, pour le signaler."""
    out = []
    for x in inlines:
        t, c = x["t"], x.get("c")
        if t == "Str":
            out.append(c)
        elif t in ("Space", "SoftBreak"):
            out.append(" ")
        elif t == "Math":
            out.append("$…$")
        elif t in CONTENEURS:
            out.append(texte(c))
        elif t in ("Quoted", "Span", "Link"):
            out.append(texte(c[1]))
    return "".join(out)


def paragraphes(blocks):
    """Paragraphes (listes d'éléments en ligne) d'une liste de blocs pandoc, légendes comprises."""
    for b in blocks:
        t, c = b["t"], b.get("c")
        if t in ("Para", "Plain"):
            yield c
        elif t in ("Div", "BlockQuote"):
            yield from paragraphes(c[1] if t == "Div" else c)
        elif t in ("BulletList", "OrderedList"):
            for item in (c if t == "BulletList" else c[1]):
                yield from paragraphes(item)
        elif t == "Figure":
            yield from paragraphes(c[1][1])
        elif t == "Table":
            yield from paragraphes(c[1][1])


def controle(chemin, limite=100):
    dossier = os.path.dirname(os.path.abspath(chemin))
    source = re.sub(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", "", open(chemin).read(),
                    flags=re.S)  # les références ne sont pas de la prose
    arbre = json.loads(subprocess.run(["pandoc", "-f", "latex", "-t", "json"], input=source, cwd=dossier,
                                      capture_output=True, text=True, check=True).stdout)
    resume = arbre["meta"].get("abstract", {}).get("c", [])
    tous = [p for p in list(paragraphes(resume)) + list(paragraphes(arbre["blocks"])) if mots(p)]
    trop = [(mots(p), texte(p)) for p in tous if mots(p) >= limite]
    longueurs = sorted(mots(p) for p in tous)
    print(f"{len(tous)} paragraphes ; médiane {longueurs[len(longueurs) // 2]} mots, maximum {longueurs[-1]} "
          f"; limite {limite}")
    for n, t in trop:
        print(f"  {n} mots : {t[:90]}…")
    return not trop


assert mots([{"t": "Str", "c": "Deux"}, {"t": "Space"}, {"t": "Math", "c": [{"t": "InlineMath"}, "x"]},
             {"t": "Str", "c": "."}, {"t": "Cite", "c": [[], []]}]) == 2, "formule = 1 mot, ponctuation et citation = 0"

if __name__ == "__main__":
    fichier = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "synthese.tex")
    sys.exit(0 if controle(fichier, int(sys.argv[2]) if len(sys.argv) > 2 else 100) else 1)
