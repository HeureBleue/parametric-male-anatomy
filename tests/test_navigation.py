"""Rotation de la vue avec axes verrouillables (rendu/navigation.py), sans fenêtre."""
import numpy as np
import pytest

from modeleur.rendu.navigation import INCLINAISON_MAX, orbiter, redresser, repere_camera

F = np.array([0.0, 0.0, 5.0])


def _ecran(p, h, q):
    """Coordonnées écran (droite, haut) d'un point q pour la caméra (p, h) visant F."""
    _, droite, haut = repere_camera(p, F, h)
    return np.array([(q - F) @ droite, (q - F) @ haut])


def _camera(azimut=30.0, elevation=20.0, distance=40.0):
    a, e = np.radians(azimut), np.radians(elevation)
    p = F + distance * np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])
    return p, redresser(p, F)


@pytest.mark.parametrize("libres", [(True, True, False), (True, True, True)])
def test_le_modele_suit_la_souris(libres):
    """Le point du modèle tourné vers la caméra part dans le sens du glissement."""
    p, h = _camera()
    v, _, _ = repere_camera(p, F, h)
    q = F - 3.0 * v                                  # face visible
    for dx, dy, attendu in ((20, 0, (1, 0)), (-20, 0, (-1, 0)), (0, 20, (0, 1)), (0, -20, (0, -1))):
        p2, h2 = orbiter(p, F, h, dx, dy, libres)
        s = _ecran(p2, h2, q)
        k = int(np.argmax(np.abs(attendu)))
        assert np.sign(s[k]) == attendu[k], (dx, dy, s)
        assert np.isclose(np.linalg.norm(p2 - F), np.linalg.norm(p - F))   # distance conservée


def test_platine_jamais_a_l_envers():
    """X et Y libres : l'horizon reste droit et l'inclinaison bornée, même après de grands
    glissements dans tous les sens."""
    p, h = _camera()
    rng = np.random.default_rng(1)
    for _ in range(300):
        p, h = orbiter(p, F, h, *rng.normal(0, 60, 2), (True, True, False))
        v, droite, haut = repere_camera(p, F, h)
        assert abs(droite[1]) < 1e-9                 # pas de roulis : la droite de l'écran est horizontale
        assert haut[1] > 0                           # jamais la tête en bas
        assert abs(np.degrees(np.arcsin(v[1]))) <= INCLINAISON_MAX + 1e-6
    p, h = orbiter(p, F, h, 0, 5000, (True, True, False))
    assert np.degrees(np.arcsin(-repere_camera(p, F, h)[0][1])) == pytest.approx(-INCLINAISON_MAX)


@pytest.mark.parametrize("i", [0, 1, 2])
def test_un_seul_axe_libre(i):
    """Un seul axe libre : la caméra tourne autour de cet axe du monde (passant par le point
    visé), quel que soit le sens du glissement."""
    p, h = _camera()
    libres = tuple(j == i for j in range(3))
    for dx, dy in ((30, 0), (0, 30), (25, -40)):
        p2, h2 = orbiter(p, F, h, dx, dy, libres)
        assert (p2 - F)[i] == pytest.approx((p - F)[i])
        assert h2[i] == pytest.approx(h[i])


def test_tout_bloque():
    p, h = _camera()
    p2, h2 = orbiter(p, F, h, 50, 50, (False, False, False))
    assert np.allclose(p2, p) and np.allclose(h2, h)


def test_redresser():
    p, _ = _camera(10, 35)
    h = redresser(p, F)
    v, droite, haut = repere_camera(p, F, h)
    assert abs(droite[1]) < 1e-12 and haut[1] > 0 and abs(h @ v) < 1e-12
    # vue exactement de dessus : un haut valide quand même
    h = redresser(F + [0, 30, 0], F)
    assert np.isclose(np.linalg.norm(h), 1) and abs(h[1]) < 1e-12
