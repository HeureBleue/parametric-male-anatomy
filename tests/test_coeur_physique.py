"""Cœur physique unifié : la peau du scrotum à l'équilibre."""
import numpy as np
import pytest

pytest.importorskip("warp")

from modeleur.geometrie.modele import construire_modele
from modeleur.parametres import Parametres


def _modele(**posture):
    p = Parametres()
    p.scrotum.coeur = True
    for cle, v in posture.items():
        setattr(p.posture, cle, v)
    return construire_modele(p)


def test_equilibre_et_volume():
    m = _modele()
    assert not m.remarques
    r = m.pieces["verge"].infos["coeur"]
    assert r["vitesse"] < 3.0                                   # cm/s : au repos
    assert abs(r["volume"] - r["volume_cible"]) < 0.03 * r["volume_cible"]
    assert np.isfinite(m.pieces["verge"].points).all()


def test_pesanteur_orientable():
    """Couché sur le dos, le sac ne pend plus vers les pieds : son point le plus bas remonte."""
    debout = _modele()
    couche = _modele(gravite_inclinaison=90.0)
    base = debout.pieces["verge"].infos["peau_unique"]["debut_poche"]
    assert couche.pieces["verge"].points[base:, 1].min() > debout.pieces["verge"].points[base:, 1].min() + 0.2


def test_tige_posee_sur_le_sac():
    """Au repos, tige (poutre 3D) et sac simulé s'accordent, et la tige pend."""
    p = Parametres()
    p.scrotum.coeur = True
    p.erection.taux = 0.0
    m = construire_modele(p)
    etat = m.contexte["erection"]
    assert etat.coeur["passes"][-1] < 0.1                      # rad : l'axe ne bouge presque plus
    assert m.axe.points[-1, 1] < -1.0                           # la pointe est sous la racine


def test_tige_tombe_sur_le_cote():
    """Couché sur le côté gauche, la tige au repos part du même côté que la pesanteur."""
    p = Parametres()
    p.scrotum.coeur = True
    p.erection.taux = 0.0
    p.posture.gravite_roulis = 90.0
    m = construire_modele(p)
    from modeleur.physique.sac import pesanteur
    assert m.axe.points[-1, 0] * pesanteur(p.posture)[0] > 0


def test_peau_unique_verge_et_sac():
    """Avec le cœur, le prépuce est simulé avec le sac, dans la même résolution : le manchon est
    là, accroché au bord du sac, et le sac garde son volume. La peau est lâche à la couture et
    tendue sur la verge (dégradé de tension)."""
    from modeleur.geometrie import peau_unique, scrotum
    from modeleur.geometrie.verge import PREPUCE
    from modeleur.physique import manchon

    vus, etire = [], []
    origine = manchon.resoudre

    def espion(*a, **k):
        r = origine(*a, **k)
        vus.append(k.get("conjoint"))
        aretes, typ, Q, nphi = a[4], a[7], a[8], k["grille"][1]
        m = typ == 0                                          # autour
        Xw = manchon.vers_monde(a[10], r[0])
        e = (np.linalg.norm(Xw[aretes[m, 0]] - Xw[aretes[m, 1]], axis=1)
             / np.linalg.norm(Q[aretes[m, 0]] - Q[aretes[m, 1]], axis=1))
        rang = aretes[m, 0] // nphi
        etire.append((e[(rang >= 2) & (rang < 8)].mean(), e[(rang >= 35) & (rang < 45)].mean()))
        return r

    p = Parametres()
    p.scrotum.coeur = True
    manchon.resoudre = espion
    try:
        m = construire_modele(p)
    finally:
        manchon.resoudre = origine
        peau_unique._CACHE.clear()
        scrotum._CACHE.clear()
    assert not m.remarques
    piece = m.pieces["verge"]
    assert (piece.attributs["region"] == PREPUCE).any()
    assert vus and vus[-1] is not None and vus[-1].get("liens", 0) > 20
    r = piece.infos["coeur"]
    assert abs(r["volume"] - r["volume_cible"]) < 0.05 * r["volume_cible"]
    assert np.isfinite(piece.points).all()
    base, tige = etire[-1]
    assert base < tige - 0.08


def test_reproductible():
    """Mêmes réglages, même résultat au point près (sommes du cœur en virgule fixe)."""
    from modeleur.geometrie import peau_unique, scrotum
    p = Parametres()
    p.scrotum.coeur = True
    vus = []
    for _ in range(2):
        peau_unique._CACHE.clear()
        scrotum._CACHE.clear()
        vus.append(construire_modele(p).pieces["verge"].points.copy())
    peau_unique._CACHE.clear()
    scrotum._CACHE.clear()
    assert vus[0].shape == vus[1].shape
    assert np.array_equal(vus[0], vus[1])
