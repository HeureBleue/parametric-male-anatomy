"""Langue de l'interface.

Les textes du code sont en français. `tr()` les traduit dans la langue choisie.
L'anglais est la langue par défaut. Les traductions figurent dans `modeleur/traductions/`.
Si une traduction manque, `tr()` conserve le texte français.

Exemple : tr("Vue {nom}", nom="face") donne "View face" en anglais et "Vue face" en français.

Le choix de langue de l'onglet Réglages est enregistré dans config.ini.
Les fenêtres chargent leurs textes au lancement. Un changement de langue demande un redémarrage.
"""
from __future__ import annotations

LANGUES = {"en": "English", "fr": "Français"}
DEFAUT = "en"
_langue = DEFAUT


def definir_langue(code: str | None) -> str:
    """Choisit la langue (code inconnu → anglais) ; renvoie le code retenu."""
    global _langue
    _langue = code if code in LANGUES else DEFAUT
    return _langue


def langue() -> str:
    return _langue


def _table() -> dict:
    if _langue == "en":
        from .traductions.en import TEXTES
        return TEXTES
    return {}


MANQUANTS: set[str] = set()      # textes demandés sans traduction (vérifiés par les tests)


def tr(texte: str, **valeurs) -> str:
    """Traduit `texte` (source française) puis remplace les champs {nom} par `valeurs`."""
    t = texte
    if texte and _langue != "fr":
        t = _table().get(texte)
        if t is None:
            MANQUANTS.add(texte)
            t = texte
    return t.format(**valeurs) if valeurs else t


def tr_reglage(groupe: str, cle: str, libelle: str, aide: str) -> tuple[str, str]:
    """Libellé et aide d'un réglage du modèle dans la langue choisie."""
    if _langue != "en":
        return libelle, aide
    from .traductions.en import REGLAGES
    return REGLAGES.get(f"{groupe}.{cle}", (libelle, aide))


def tr_unite(unite: str) -> str:
    if _langue != "en" or not unite:
        return unite
    from .traductions.en import UNITES
    return UNITES.get(unite, unite)


def nombre(x: float, decimales: int = 1) -> str:
    """Nombre avec le séparateur décimal de la langue (0.72 en anglais, 0,72 en français)."""
    t = f"{x:.{decimales}f}"
    return t.replace(".", ",") if _langue == "fr" else t
