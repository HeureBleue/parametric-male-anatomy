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
