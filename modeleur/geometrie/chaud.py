"""Départs à chaud d'une construction de modèle.

Pendant une même construction (`construction()`, ouverte par `construire_modele`), une résolution
peut repartir de l'équilibre de la précédente : les passes du cœur physique reprennent ainsi la
peau de la passe d'avant. Jamais d'un modèle construit avant : le résultat d'un calcul complet ne
dépend que des réglages, pas de l'historique de l'interface. Hors construction (appel direct d'une
fonction), rien n'est gardé : chaque résolution part à froid.
"""
import contextvars
import hashlib
from contextlib import contextmanager

import numpy as np

_ETATS = contextvars.ContextVar("etats_chauds", default=None)


@contextmanager
def construction():
    """Ouvre la mémoire des départs à chaud (une construction imbriquée reprend la même)."""
    if _ETATS.get() is not None:
        yield
        return
    jeton = _ETATS.set({})
    try:
        yield
    finally:
        _ETATS.reset(jeton)


def lire(cle):
    d = _ETATS.get()
    return None if d is None else d.get(cle)


def ranger(cle, valeur):
    d = _ETATS.get()
    if d is not None:
        d[cle] = valeur


def empreinte(etat):
    """Empreinte d'un état de départ (tableaux, nombres, tuples ; None : départ à froid). Les
    résultats gardés en cache en dépendent : un même départ donne exactement le même équilibre."""
    if etat is None:
        return b"froid"
    h = hashlib.blake2b(digest_size=16)

    def ajouter(x):
        if isinstance(x, (tuple, list)):
            for y in x:
                ajouter(y)
        elif x is None:
            h.update(b"-")
        else:
            h.update(np.ascontiguousarray(x).tobytes())
    ajouter(etat)
    return h.digest()
