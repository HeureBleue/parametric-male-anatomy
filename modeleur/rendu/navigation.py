"""Rotation de la vue au bouton gauche, avec axes de rotation verrouillables.

Les axes sont ceux du monde (X latéral, Y vertical, Z vers l'avant). Chacun peut être
libre ou bloqué :

* X, Y et Z libres : boule de commande (« trackball ») classique, sans contrainte ;
* X et Y libres, Z bloqué : **platine** (le défaut). Glisser à l'horizontale tourne autour de
  la verticale Y, à la verticale incline la vue ; l'horizon reste droit et l'inclinaison est
  bornée : le modèle ne peut plus se retrouver à l'envers ;
* autres combinaisons : la rotation que donnerait la boule de commande est projetée sur les
  axes libres. Avec seulement Z libre, par exemple, le modèle ne tourne que dans le plan Oxy.

Le calcul (`orbiter`) est en NumPy pur ; `StyleRotation` le branche sur VTK et limite le
nombre d'images par seconde pendant le glissement (moins de calcul pour la carte graphique).
"""
from __future__ import annotations

import time

import numpy as np

AXES = ("x", "y", "z")
DEGRES_PAR_PIXEL = 0.35
INCLINAISON_MAX = 88.0          # degrés au-dessus ou au-dessous de l'horizon, en platine
IMAGES_PAR_SECONDE = 60.0


def rotation(axe, angle) -> np.ndarray:
    """Matrice de rotation (Rodrigues) d'angle `angle` (radians) autour de `axe`."""
    k = np.asarray(axe, float)
    n = np.linalg.norm(k)
    if n < 1e-12 or abs(angle) < 1e-12:
        return np.eye(3)
    k = k / n
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def _norme(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def repere_camera(position, focal, haut):
    """Direction de visée, droite et haut de l'écran (orthonormés)."""
    v = _norme(np.asarray(focal, float) - np.asarray(position, float))
    droite = _norme(np.cross(v, haut))
    return v, droite, np.cross(droite, v)


def redresser(position, focal, haut=None):
    """Haut de l'écran aligné sur la verticale Y du monde (horizon droit)."""
    v = _norme(np.asarray(focal, float) - np.asarray(position, float))
    Y = np.array([0.0, 1.0, 0.0])
    h = Y - (Y @ v) * v
    if np.linalg.norm(h) < 1e-6:                 # vue exactement de dessus ou de dessous
        h = np.asarray(haut, float) if haut is not None else np.array([0.0, 0.0, -np.sign(v[1])])
        h = h - (h @ v) * v
    return _norme(h)


def orbiter(position, focal, haut, dx, dy, libres=(True, True, False), degres_par_pixel=DEGRES_PAR_PIXEL):
    """Nouvelle (position, haut) de la caméra après un glissement de (dx, dy) pixels.

    dx > 0 : la souris va à droite ; dy > 0 : elle monte (convention de VTK). Le modèle suit
    la souris : sa face visible part dans le sens du glissement. `libres` = (X, Y, Z).
    """
    p, f = np.asarray(position, float), np.asarray(focal, float)
    h = np.asarray(haut, float)
    libres = tuple(bool(b) for b in libres)
    if not any(libres) or (dx == 0 and dy == 0):
        return p, h
    ax, ay = np.radians(dx * degres_par_pixel), np.radians(dy * degres_par_pixel)
    v, droite, haut_ecran = repere_camera(p, f, h)
    E = np.eye(3)

    if libres == (True, True, False):            # platine : horizon droit, inclinaison bornée
        R = rotation(E[1], -ax)                  # lacet autour de la verticale du monde
        p1 = f + R @ (p - f)
        v1 = R @ v
        droite1 = R @ droite
        # inclinaison actuelle et bornée
        elev = np.degrees(np.arcsin(np.clip(-v1[1], -1.0, 1.0)))   # > 0 : on regarde d'en haut
        voulu = np.clip(elev + np.degrees(-ay), -INCLINAISON_MAX, INCLINAISON_MAX)
        R2 = rotation(droite1, np.radians(voulu - elev) * -1.0)
        p2 = f + R2 @ (p1 - f)
        return p2, redresser(p2, f, R2 @ (R @ haut_ecran))

    # boule de commande : rotation de la caméra = −(rotation du modèle)
    omega = -ax * haut_ecran + ay * droite
    omega = np.array([omega[i] if libres[i] else 0.0 for i in range(3)])
    angle = np.linalg.norm(omega)
    if angle < 1e-12:
        return p, h
    R = rotation(omega, angle)
    return f + R @ (p - f), R @ h


class StyleRotation:
    """Style d'interaction VTK : bouton gauche = `orbiter` ; Maj + gauche, milieu, molette et
    droit gardent le comportement de VTK (déplacer, zoomer).

    `debut` et `fin` sont appelés au début et à la fin d'une rotation (la scène y allège puis
    rétablit le rendu) ; les rendus pendant le glissement sont limités à IMAGES_PAR_SECONDE.
    """

    def __init__(self, plotter, debut=None, fin=None):
        import vtk
        self.pl = plotter
        self.libres = [True, True, False]
        self.debut, self.fin = debut, fin
        self._tourne = False
        self._dernier_rendu = 0.0
        self._en_retard = False
        self.style = vtk.vtkInteractorStyleTrackballCamera()
        self.style.AddObserver("LeftButtonPressEvent", self._presse)
        self.style.AddObserver("LeftButtonReleaseEvent", self._relache)
        self.style.AddObserver("MouseMoveEvent", self._bouge)

    def installer(self):
        # par l'API de pyvista : il réinstalle « son » style à certains moments (graphiques
        # interactifs, menus…) ; déclaré ainsi, c'est le nôtre qu'il remet
        self.pl.iren.style = self.style
        self.style.SetCurrentRenderer(self.pl.renderer)

    @property
    def _iren(self):
        return self.style.GetInteractor()

    def _presse(self, obj, _evt):
        iren = self._iren
        if iren.GetShiftKey():
            obj.OnLeftButtonDown()               # Maj : déplacer (Ctrl + Maj : zoomer), comme VTK
            return
        if not any(self.libres):                 # tout bloqué : le glisser-gauche ne fait rien
            return
        self._tourne = True
        if self.debut:
            self.debut()

    def _relache(self, obj, _evt):
        if not self._tourne:
            obj.OnLeftButtonUp()
            return
        self._tourne = False
        if self.fin:
            self.fin()
        self._rendre(force=True)

    def _bouge(self, obj, _evt):
        if not self._tourne:
            obj.OnMouseMove()
            return
        iren = self._iren
        x, y = iren.GetEventPosition()
        x0, y0 = iren.GetLastEventPosition()
        cam = self.pl.renderer.GetActiveCamera()
        p, h = orbiter(cam.GetPosition(), cam.GetFocalPoint(), cam.GetViewUp(), x - x0, y - y0, self.libres)
        cam.SetPosition(*p)
        cam.SetViewUp(*h)
        cam.OrthogonalizeViewUp()
        self.pl.renderer.ResetCameraClippingRange()
        self._rendre()

    def _rendre(self, force=False):
        maintenant = time.perf_counter()
        if force or maintenant - self._dernier_rendu >= 1.0 / IMAGES_PAR_SECONDE:
            self._dernier_rendu = maintenant
            self.pl.render()
