"""Relief de la face avant du socle (geometrie/pubis.py)."""
import numpy as np

from modeleur import parametres as P
from modeleur.geometrie.pubis import DEBUT_RELIEF, recul, recul_et_pente, relief_socle

R_IN, R, H_M = 2.5, 9.0, 1.0


def _relief(**k):
    so = P.Parametres().socle
    for c, v in k.items():
        setattr(so, c, v)
    return relief_socle(so)


def test_perinee_recule_entre_les_cuisses():
    rel = _relief()
    centre = recul(0.0, -7.0, R_IN, R, H_M, rel)
    cuisse = recul(7.0, -7.0, R_IN, R, H_M, rel)
    dessus = recul(0.0, 7.0, R_IN, R, H_M, rel)
    assert centre > cuisse + 1.0          # l'entrejambe recule, les cuisses restent en avant
    assert centre > dessus + 1.0          # le mont du pubis ne recule pas comme le périnée


def test_plat_au_depart_du_conge():
    """Le relief du bas ne commence qu'après DEBUT_RELIEF : la paroi reste celle du mont du
    pubis là où le congé la rejoint."""
    sans = (0.0, 6.0, 0.0, 9.0)
    for phi in np.linspace(0, 2 * np.pi, 13):
        x, y = -R_IN * np.sin(phi), R_IN * np.cos(phi)
        assert abs(recul(x, y, R_IN, R, H_M, _relief(pli_aine=1.0)) - recul(x, y, R_IN, R, H_M, sans)) < 1e-9


def test_continuite_et_pente():
    rel = _relief(pli_aine=1.0)
    x, y = np.meshgrid(np.linspace(-8, 8, 81), np.linspace(-8.5, 8, 81))
    h, hx, hy = recul_et_pente(x, y, R_IN, R, H_M, rel)
    assert np.isfinite(h).all() and (h >= -1e-12).all()
    # pente bornée : pas de marche dans la paroi
    assert np.abs(hx).max() < 3 and np.abs(hy).max() < 3


def test_sans_relief_identique_au_mont_seul():
    x, y = np.array([0.0, 3.0, -4.0]), np.array([-6.0, 2.0, -3.0])
    a = recul(x, y, R_IN, R, H_M, (0.0, 6.0, 0.0, 9.0))
    from modeleur.geometrie import fonctions as F
    w = np.clip((R - np.hypot(x, y)) / (R - R_IN), 0, 1)
    assert np.allclose(a, H_M * (1 - F.transition(w)))
