"""Suivi et annulation d'un calcul physique long, sans dépendance à l'interface.

Le moteur appelle `signaler` (où il en est) et `verifier` (lève `Annulation` si l'arrêt a été
demandé) ; l'interface lit `lire()` depuis son propre fil et appelle `annuler()`.
"""
from __future__ import annotations

import threading

_verrou = threading.Lock()
_etat = {"annuler": False, "passe": 0, "passes": 0, "ecart": None, "texte": ""}


class Annulation(Exception):
    """Le calcul a été arrêté à la demande de l'utilisateur."""


def demarrer():
    with _verrou:
        _etat.update(annuler=False, passe=0, passes=0, ecart=None, texte="")


def annuler():
    with _verrou:
        _etat["annuler"] = True


def verifier():
    if _etat["annuler"]:
        raise Annulation()


def signaler(passe=None, passes=None, ecart=None, texte=None):
    with _verrou:
        if passe is not None:
            _etat["passe"] = int(passe)
        if passes is not None:
            _etat["passes"] = int(passes)
        if ecart is not None:
            _etat["ecart"] = float(ecart)
        if texte is not None:
            _etat["texte"] = texte
    verifier()


def lire() -> dict:
    with _verrou:
        return dict(_etat)
