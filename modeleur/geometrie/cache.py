"""Cache LRU borné en mémoire, pour les résultats intermédiaires de la construction.

Les entrées les moins récemment utilisées sont évincées dès que la taille estimée (somme des
tableaux numpy contenus) dépasse le budget : la mémoire du programme reste stable, quel que
soit le nombre de réglages essayés.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np


def taille(objet, _vus=None) -> int:
    """Octets occupés par les tableaux numpy contenus dans `objet` (estimation)."""
    if _vus is None:
        _vus = set()
    if id(objet) in _vus:
        return 0
    _vus.add(id(objet))
    if isinstance(objet, np.ndarray):
        return int(objet.nbytes)
    if isinstance(objet, (tuple, list)):
        return sum(taille(x, _vus) for x in objet)
    if isinstance(objet, dict):
        return sum(taille(x, _vus) for x in objet.values())
    if hasattr(objet, "__dict__"):
        return sum(taille(x, _vus) for x in vars(objet).values())
    if hasattr(objet, "data") and hasattr(objet, "indices"):     # arbres KD, matrices creuses
        return int(getattr(objet.data, "nbytes", 0)) * 2
    return 64


class CacheLRU:
    """Dictionnaire à éviction LRU sous un budget d'octets (interface d'un dict)."""

    def __init__(self, octets_max: int):
        self.octets_max = int(octets_max)
        self._d: OrderedDict = OrderedDict()
        self._t: dict = {}
        self.octets = 0

    def __contains__(self, cle):
        return cle in self._d

    def __getitem__(self, cle):
        self._d.move_to_end(cle)
        return self._d[cle]

    def get(self, cle, defaut=None):
        if cle in self._d:
            return self[cle]
        return defaut

    def __setitem__(self, cle, valeur):
        if cle in self._d:
            self.octets -= self._t[cle]
        self._d[cle] = valeur
        self._d.move_to_end(cle)
        self._t[cle] = taille(valeur)
        self.octets += self._t[cle]
        while self.octets > self.octets_max and len(self._d) > 1:
            vieille, _ = self._d.popitem(last=False)
            self.octets -= self._t.pop(vieille)

    def __len__(self):
        return len(self._d)

    def clear(self):
        self._d.clear()
        self._t.clear()
        self.octets = 0
