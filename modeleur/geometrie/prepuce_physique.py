"""Prépuce physique (prototype) : un manchon de peau élastique simulé sur le corps de la verge.

Le corps (tige et gland, sans prépuce) est construit d'abord ; la peau du prépuce est ensuite
une membrane de particules qui cherche son équilibre (dynamique par positions étendue, XPBD,
avec de petits pas amortis jusqu'au repos) :

* **élasticité** : chaque arête de la grille (autour, le long, en diagonale) a une longueur de
  repos ; la raideur suit la courbe en J de la peau (molle au début, raide quand elle est très
  étirée) et presque nulle en compression : comprimée, la peau plisse au lieu de pousser ;
* **flexion** : arêtes à un sommet d'écart, souples ;
* **adhérence** : sur la tige, la peau est tenue au corps (dartos) ; les premières rangées sont
  fixes. « Rétraction / avancée » déplace cette zone collée et tire ou pousse le reste ;
* **serrage** : la peau se resserre naturellement vers l'orifice (rayon de repos de l'orifice) ;
  sur le gland, elle est étirée et serre ;
* **contact** : la peau ne traverse pas le corps (gland compris), avec un peu de frottement ;
* **pesanteur** : celle de la posture, avec la masse réelle de la peau (≈ 1,1 g/cm³).

La résolution se fait sur le cœur physique (physique/manchon.py : contacts avec la vraie
surface du corps, gland compris, et de la peau avec elle-même) ; sans Warp, sur le solveur
Numba du prototype. Côté ventral, le manchon part juste au-dessus de la couture du sac (peau
unique) : la peau du sac prolonge celle de la verge sans être recouverte.

Les longueurs de repos viennent de la verge en érection complète (la peau ne change pas de
taille) : quand le corps rétrécit, la même peau est trop grande, elle avance et plisse.

La simulation travaille dans le repère redressé de l'axe (x, y autour, z = abscisse) ; le
résultat est ensuite balayé le long de l'axe courbe. On en tire le feuillet interne (contre le
corps), le feuillet externe (épaisseur, amincie quand la peau s'étire, volume conservé) et le
bord arrondi de l'orifice, ajoutés à la pièce de la verge.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from . import fonctions as F

# --------------------------------------------------------------------------- matériau (CGS)
PESANTEUR = 981.0             # cm/s²
DENSITE = 1.1                 # g/cm³
MODULE_PIED = 1.5e5           # dyn/cm² (0,015 MPa) : pied de la courbe en J (peau à peine tendue)
COURBE_J = 20.0               # raidissement : E = E₀ (1 + J·(ε − ε_pied)) au-delà du pied
EPS_PIED = 0.25               # pied de la courbe en J : la prétension d'érection y reste souple
MOU_COMPRESSION = 0.02        # raideur relative en compression (la peau plisse)
FLEXION = 0.6                 # raideur relative des arêtes de flexion
CISAILLEMENT = 0.3            # raideur relative des diagonales
ADHERENCE = 4.0e3             # dyn/cm : tenue de la peau collée sur la tige (par particule)
FROTTEMENT = 0.15             # frottement au contact (0 : glisse, 1 : colle)
PRETENSION = 0.20             # la peau est tendue d'environ 20 % en érection (très tendue sur la verge)
MARGE = 0.01                  # cm entre le corps et le feuillet interne
DT = 2.0e-3                   # s
PAS = 400
ITERATIONS = 4                # passes de contraintes par pas
AMORTI = 0.92                 # vitesse gardée à chaque pas (on cherche le repos)
PAS_RANGEE = 0.08             # cm entre deux rangées de particules
N_PHI = 96
RACINE = 0.2                  # cm : la peau simulée part de la racine (jonction avec le pubis)
ENFOUI_BASE = 0.6             # cm : longueur sur laquelle la base du manchon s'enfonce dans le corps
FONDU_BASE = 1.5              # cm : l'épaisseur du feuillet part de zéro à la base (pas de marche)
RESERVE_TIGE = 0.2            # part du raccourcissement de la tige dont la peau avance (le reste
                              # plisse sur la tige)
DEPASSE_COUTURE = 0.25        # cm : le manchon part ce peu au-dessus de la couture du sac
RACCORD_COUTURE = 0.6         # rad : raccord du début du manchon de part et d'autre de la couture
LIBRE_AVANT_SILLON = 0.5      # cm de peau externe libre avant l'attache du feuillet interne
ATTACHE_INTERNE = 0.4         # cm (peau au repos) de feuillet interne tenu au gland avant son attache :
                              # sans lui, le surplus remonte en boucle par-dessus le feuillet externe
GRADIENT_BASE = 2.5           # cm (peau au repos) : avec le cœur physique, la prétension monte de 0 à la
                              # base (prolongement du sac, lâche) à PRETENSION au-delà (verge tendue)
PRETENSION_BASE = -0.05        # avec le cœur, prétension à la couture (négative : peau en excès, lâche)
ADHERENCE_BASE = 0.05         # avec le cœur, adhérence relative à la couture : la peau lâche de la base
                              # glisse et plisse ; elle remonte à ADHERENCE sur GRADIENT_BASE


# --------------------------------------------------------------------------- corps
class Corps:
    """Rayon du corps ρ_b(a, φ) sur une table régulière en a (enveloppe supérieure par méridien),
    pour le contact, et repère de l'axe pour la pesanteur."""

    def __init__(self, rv, pas=0.02):
        pe = rv.infos["peau"]
        idx = pe["idx"]
        X = rv.piece.points[idx]
        self.axial = pe["axial"]
        rho = np.linalg.norm(X - pe["centre"], axis=-1)
        nt, nphi = idx.shape
        self.phi = rv.piece.attributs["angle"][idx[nt // 2]].astype(float)
        self.L = float(pe["L"])
        a0 = float(np.min(self.axial))
        self.a = np.arange(a0, self.L + 0.5, pas)
        table = np.zeros((len(self.a), nphi))
        for j in range(nphi):
            # méridien densifié, puis maximum par case (enveloppe : la peau ne rentre pas sous
            # un surplomb)
            u = np.linspace(0, nt - 1, 6 * nt)
            aj = np.interp(u, np.arange(nt), self.axial[:, j])
            rj = np.interp(u, np.arange(nt), rho[:, j])
            k = np.clip(np.round((aj - a0) / pas).astype(int), 0, len(self.a) - 1)
            np.maximum.at(table[:, j], k, rj)
        # cases vides à l'intérieur (méridien très incliné) : interpolées
        for j in range(nphi):
            c = table[:, j]
            plein = c > 0
            dernier = np.nonzero(plein)[0].max()
            c[:dernier] = np.interp(self.a[:dernier], self.a[plein], c[plein])
        self.table = table
        self.pas, self.a0 = pas, a0

    def rayon(self, a, phi):
        """ρ_b interpolé (tableaux de même forme)."""
        nphi = len(self.phi)
        u = np.clip((a - self.a0) / self.pas, 0, len(self.a) - 1.001)
        i = u.astype(int)
        fu = u - i
        v = (phi % (2 * np.pi)) / (2 * np.pi) * nphi
        j = v.astype(int) % nphi
        fv = v - np.floor(v)
        j1 = (j + 1) % nphi
        T = self.table
        return ((1 - fu) * ((1 - fv) * T[i, j] + fv * T[i, j1]) + fu * ((1 - fv) * T[i + 1, j] + fv * T[i + 1, j1]))

    def enveloppe(self, a, j):
        """Rayon de la peau drapée sur le méridien j : creux comblés (sillon ponté)."""
        c = self.table[:, j]
        pont = np.minimum(np.maximum.accumulate(c), np.maximum.accumulate(c[::-1])[::-1])
        return np.interp(a, self.a, pont, right=0.0)


def _pesanteur_locale(axe, a):
    """Pesanteur (vers −y du monde) dans le repère redressé (x = φ 0, y = φ π/2, z = axe)."""
    z0 = np.zeros_like(a)
    O = axe.balayer(a, z0, z0)
    ex = axe.balayer(a, z0 + 1.0, z0) - O
    ey = axe.balayer(a, z0 + 1.0, z0 + 0.5 * np.pi) - O
    ez = axe.balayer(a + 1e-3, z0, z0) - O
    ez /= np.linalg.norm(ez, axis=1, keepdims=True)
    bas = np.array([0.0, -1.0, 0.0])
    return PESANTEUR * np.column_stack([ex @ bas, ey @ bas, ez @ bas])


# --------------------------------------------------------------------------- solveur (Numba)
@njit(cache=True)
def _resoudre(x, v, inv_m, cible, k_colle, aretes, repos, raideur, typ, table, a0, pas_a, nphi_b,
              g_table, g_a0, g_pas, marge, dt, pas, iterations, amorti, frottement, nt, nphi, ecart,
              exclus):
    n = x.shape[0]
    ne = aretes.shape[0]
    lam = np.zeros(ne)
    lam_c = np.zeros(n)
    x_avant = np.empty_like(x)
    deux_pi = 2.0 * np.pi
    na = table.shape[0]
    for _ in range(pas):
        # prédiction : vitesse amortie + pesanteur
        for p in range(n):
            x_avant[p, 0] = x[p, 0]
            x_avant[p, 1] = x[p, 1]
            x_avant[p, 2] = x[p, 2]
            if inv_m[p] > 0:
                k = int((x[p, 2] - g_a0) / g_pas)
                k = min(max(k, 0), g_table.shape[0] - 1)
                for d in range(3):
                    v[p, d] = amorti * v[p, d] + dt * g_table[k, d]
                    x[p, d] += dt * v[p, d]
        lam[:] = 0.0
        lam_c[:] = 0.0
        for it in range(iterations):
            # élasticité (Gauss-Seidel, une itération par petit pas)
            for e in range(ne):
                i = aretes[e, 0]
                j = aretes[e, 1]
                w = inv_m[i] + inv_m[j]
                if w == 0.0:
                    continue
                dx = x[i, 0] - x[j, 0]
                dy = x[i, 1] - x[j, 1]
                dz = x[i, 2] - x[j, 2]
                L = np.sqrt(dx * dx + dy * dy + dz * dz)
                if L < 1e-9:
                    continue
                L0 = repos[e]
                eps = L / L0 - 1.0
                if typ[e] >= 2:          # flexion, cisaillement : symétriques
                    E = 1.0
                elif eps < 0.0:
                    E = MOU_COMPRESSION
                elif eps < EPS_PIED:
                    E = 1.0
                else:
                    E = 1.0 + COURBE_J * (eps - EPS_PIED)
                k = raideur[e] * E
                if typ[e] == 2:
                    k *= FLEXION
                elif typ[e] == 3:
                    k *= CISAILLEMENT
                alpha = 1.0 / (k * dt * dt)
                C = L - L0
                dl = (-C - alpha * lam[e]) / (w + alpha)
                lam[e] += dl
                s = dl / L
                x[i, 0] += inv_m[i] * s * dx
                x[i, 1] += inv_m[i] * s * dy
                x[i, 2] += inv_m[i] * s * dz
                x[j, 0] -= inv_m[j] * s * dx
                x[j, 1] -= inv_m[j] * s * dy
                x[j, 2] -= inv_m[j] * s * dz
            # adhérence (peau collée sur la tige)
            for p in range(n):
                if inv_m[p] > 0 and k_colle[p] > 0:
                    alpha = 1.0 / (k_colle[p] * dt * dt)
                    for d in range(3):
                        C = x[p, d] - cible[p, d]
                        x[p, d] += (-C) * inv_m[p] / (inv_m[p] + alpha)
            # contact avec le corps (champ de hauteur ρ_b(a, φ), normale dans le plan du méridien)
            for p in range(n):
                if inv_m[p] == 0.0:
                    continue
                a = x[p, 2]
                rho = np.sqrt(x[p, 0] ** 2 + x[p, 1] ** 2)
                u = (a - a0) / pas_a
                if u < 0.0 or u > na - 2.001:
                    continue
                i0 = int(u)
                fu = u - i0
                phi = np.arctan2(x[p, 1], x[p, 0])
                if phi < 0:
                    phi += deux_pi
                vv = phi / deux_pi * nphi_b
                j0 = int(vv) % nphi_b
                fv = vv - np.floor(vv)
                j1 = (j0 + 1) % nphi_b
                r0 = (1 - fv) * table[i0, j0] + fv * table[i0, j1]
                r1 = (1 - fv) * table[i0 + 1, j0] + fv * table[i0 + 1, j1]
                rb = (1 - fu) * r0 + fu * r1 + marge
                if rho >= rb:
                    continue
                pente = (r1 - r0) / pas_a
                nrm = np.sqrt(1.0 + pente * pente)
                prof = (rb - rho) / nrm
                if rho > 1e-9:
                    cx, cy = x[p, 0] / rho, x[p, 1] / rho
                else:
                    cx, cy = 1.0, 0.0
                # normale (radiale − pente · axe) / nrm
                x[p, 0] += prof * cx / nrm
                x[p, 1] += prof * cy / nrm
                x[p, 2] += prof * (-pente) / nrm
                # frottement : on retire une part du glissement tangent depuis le début du pas
                if it == iterations - 1:
                    nx, ny, nz = cx / nrm, cy / nrm, -pente / nrm
                    gx = x[p, 0] - x_avant[p, 0]
                    gy = x[p, 1] - x_avant[p, 1]
                    gz = x[p, 2] - x_avant[p, 2]
                    gn = gx * nx + gy * ny + gz * nz
                    x[p, 0] -= frottement * (gx - gn * nx)
                    x[p, 1] -= frottement * (gy - gn * ny)
                    x[p, 2] -= frottement * (gz - gn * nz)
            _feuillets(x, inv_m, nt, nphi, ecart, exclus)
        for p in range(n):
            if inv_m[p] > 0:
                for d in range(3):
                    v[p, d] = (x[p, d] - x_avant[p, d]) / dt
    return x


@njit(cache=True)
def _feuillets(x, inv_m, nt, nphi, ecart, exclus):
    """Contact entre les deux feuillets, colonne par colonne : le pli est la rangée la plus
    avancée ; avant lui, le feuillet externe ; après lui, le feuillet interne, dessous. Le
    feuillet externe reste au moins à `ecart` au-dessus de l'interne (rangées proches du pli
    exclues : elles forment le bord arrondi)."""
    for j in range(nphi):
        f = 0
        zmax = -1e30
        for i in range(nt):
            z = x[i * nphi + j, 2]
            if z > zmax:
                zmax = z
                f = i
        debut_int = f + exclus
        fin_ext = f - exclus
        if debut_int >= nt - 1 or fin_ext <= 0:
            continue
        # feuillet interne parcouru de la fin (attache) vers le pli : abscisses croissantes
        q = nt - 1
        for i in range(fin_ext):
            p = i * nphi + j
            if inv_m[p] == 0.0:
                continue
            a = x[p, 2]
            while q - 1 >= debut_int and x[(q - 1) * nphi + j, 2] < a:
                q -= 1
            if q - 1 < debut_int:
                continue
            p0 = q * nphi + j
            p1 = (q - 1) * nphi + j
            a0 = x[p0, 2]
            a1 = x[p1, 2]
            if a < a0 or a > a1:
                continue
            u = (a - a0) / max(a1 - a0, 1e-9)
            r0 = np.sqrt(x[p0, 0] ** 2 + x[p0, 1] ** 2)
            r1 = np.sqrt(x[p1, 0] ** 2 + x[p1, 1] ** 2)
            h = (1 - u) * r0 + u * r1 + ecart
            r = np.sqrt(x[p, 0] ** 2 + x[p, 1] ** 2)
            if r < h and r > 1e-9:
                k = h / r
                x[p, 0] *= k
                x[p, 1] *= k


# --------------------------------------------------------------------------- manchon
def _aretes(nt, nphi):
    """Arêtes de la grille (rangée i, colonne j périodique) : 0 autour, 1 le long, 2 flexion,
    3 diagonales."""
    I, J = np.meshgrid(np.arange(nt), np.arange(nphi), indexing="ij")
    k = lambda i, j: i * nphi + (j % nphi)        # noqa: E731
    listes = []
    for di, dj, t in ((0, 1, 0), (1, 0, 1), (0, 2, 2), (2, 0, 2), (1, 1, 3), (1, -1, 3)):
        m = I + di < nt
        listes.append(np.column_stack([k(I[m], J[m]), k(I[m] + di, J[m] + dj), np.full(m.sum(), t)]))
    A = np.concatenate(listes)
    return A[:, :2].astype(np.int64), A[:, 2].astype(np.int64)


def simuler(pr, rv, rv_ref, axe, obstacle=None, pesanteur=None, conjoint=None):
    """Feuillet de peau à l'équilibre, d'un seul tenant : peau de la tige (collée) → feuillet
    externe → orifice → feuillet interne → attache au sillon. Renvoie (X (nt, nφ, 3) dans le
    repère redressé, épaisseur d'un feuillet (nt, nφ), part de muqueuse par rangée (nt,), φ).

    Avec `obstacle` (pièce du corps, sans prépuce) et le cœur physique disponible, la
    résolution se fait sur le cœur (contacts avec la vraie surface, pesanteur `pesanteur`) ;
    sinon, solveur Numba du prototype (champ de hauteur, pesanteur vers −y)."""
    corps = Corps(rv)
    ref = corps if rv_ref is rv else Corps(rv_ref)
    prof, prof_ref = rv.infos["profil"], rv_ref.infos["profil"]
    nphi = N_PHI
    phi = np.linspace(0.0, 2 * np.pi, nphi, endpoint=False)
    jb = np.round(phi / (2 * np.pi) * len(corps.phi)).astype(int) % len(corps.phi)
    jr = np.round(phi / (2 * np.pi) * len(ref.phi)).astype(int) % len(ref.phi)
    # attache au sillon, adoucie autour (le V du frein reste, sans marche d'un méridien à l'autre)
    pied_ref = _adoucir(np.asarray(prof_ref.pied, dtype=float).ravel()[jr])
    pied = _adoucir(np.asarray(prof.pied, dtype=float).ravel()[jb])
    h = 0.5 * pr.epaisseur                     # un feuillet ; le prépuce couvrant en a deux

    # ---------------- chemin de référence (érection complète, couverture de repos) par méridien :
    # tige collée puis peau drapée jusqu'à l'orifice ; le feuillet interne revient par le même
    # chemin, dessous
    # toute la peau de la tige, depuis la racine : pas de jonction visible sur la tige
    # côté ventral, la peau du sac part de la verge (couture) : le manchon part au-dessus
    debut = _debut_par_meridien(rv, obstacle, phi)
    a_base = float(rv_ref.infos["peau"]["a_p"]) + debut
    a_racine = float(rv.infos["peau"]["a_p"]) + debut
    a_couv = pied_ref + np.maximum(pr.couverture * (ref.L - pied_ref), 0.3)
    debord = pr.debord * F.rampe(pr.couverture, 0.8, 1.0)
    chemins = []
    for j in range(nphi):
        a = np.linspace(a_base[j], a_couv[j], 400)
        r = ref.enveloppe(a, jr[j])
        if debord > 0:           # au-delà de la pointe : la peau se referme vers l'orifice
            k = np.linspace(0, 1, 40)[1:]
            a = np.concatenate([a, a[-1] + 0.7 * debord * k])
            r = np.concatenate([r, r[-1] + (pr.ouverture - r[-1]) * F.transition(k)])
        s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(a), np.diff(r)))])
        G = float(np.interp(pied_ref[j] - LIBRE_AVANT_SILLON, a, s))   # peau collée
        chemins.append((s, a, r, G))
    P = np.array([c[0][-1] for c in chemins])                     # jusqu'à l'orifice
    G = np.array([c[3] for c in chemins])
    D = P - G                                                       # feuillet externe libre
    Dint = D + LIBRE_AVANT_SILLON                                   # feuillet interne
    total = P + Dint
    nt = int(np.clip(np.ceil(total.max() / PAS_RANGEE), 40, 320)) + 1
    u = np.linspace(0.0, 1.0, nt)
    Smat = u[:, None] * total[None, :]                              # abscisse matérielle
    A_ref = np.empty((nt, nphi))
    R_ref = np.empty((nt, nphi))
    for j in range(nphi):
        s, a, r, _ = chemins[j]
        sm = Smat[:, j]
        ext = sm <= P[j]
        s_eff = np.where(ext, sm, np.maximum(2 * P[j] - sm, P[j] - Dint[j]))
        A_ref[:, j] = np.interp(s_eff, s, a)
        rr = np.interp(s_eff, s, r)
        rb = ref.rayon(A_ref[:, j], np.full(nt, ref.phi[jr[j]]))
        dessus = F.rampe(A_ref[:, j], pied_ref[j] - 0.1, pied_ref[j] + 0.3)
        R_ref[:, j] = np.where(ext, np.maximum(rr, rb) + 0.5 * h + h * dessus,
                               np.minimum(rb + 0.5 * h, rr - 0.5 * h))
    # repos : sans la prétension d'érection, et resserré vers l'orifice (des deux côtés)
    pres = np.abs(Smat - P[None, :])
    serre = F.transition(np.clip(1.0 - pres / 0.8, 0.0, 1.0))
    # prétension par rangée : pleine partout, sauf avec le cœur physique où le manchon prolonge la
    # peau du sac (une seule peau) : nulle à la couture, elle monte le long de la tige
    pre = np.full_like(Smat, PRETENSION)
    if conjoint is not None:
        pre = PRETENSION_BASE + (PRETENSION - PRETENSION_BASE) * F.transition(np.clip(Smat / GRADIENT_BASE, 0.0, 1.0))
    Zmat = np.vstack([np.zeros((1, nphi)),
                      np.cumsum(np.diff(Smat, axis=0) / (1.0 + 0.5 * (pre[1:] + pre[:-1])), axis=0)])
    dz = np.gradient(Zmat, axis=0)                                  # pas de repos de chaque rangée
    R_libre = R_ref / (1.0 + pre)                                   # rayon de repos sans serrage
    R0 = R_libre * (1.0 - serre) + (pr.ouverture + 0.5 * h) * serre
    R0 = np.maximum(R0, 0.05)
    ds = total / (nt - 1) / (1.0 + PRETENSION)
    muq = F.transition(np.clip((Smat - P[None, :] + 0.25) / 0.5, 0.0, 1.0)).mean(axis=1)

    # ---------------- état initial sur le corps actuel (sillon aligné), selon la manipulation
    # quand la verge raccourcit, la peau de la tige (de longueur fixe) pousse en partie vers l'avant
    decal = pied - pied_ref
    avance_tige = RESERVE_TIGE * np.maximum(-decal, 0.0)
    libre = D + Dint                                       # peau libre entre collage et attache
    glisse = pr.manipulation / 100.0
    # recul de la zone collée : −100 % déplie tout le feuillet interne derrière la couronne ;
    # +100 % avance jusqu'à porter le pli au-delà de la pointe
    recul_max = libre - LIBRE_AVANT_SILLON
    # avancée : le pli reste à l'orifice et le feuillet externe (non étiré) porte le pli au-delà
    # de la pointe ; le feuillet interne s'étire sur le gland
    avance_max = np.maximum(corps.L + 0.3 - D - (pied - LIBRE_AVANT_SILLON) - avance_tige, 0.0)
    delta = np.where(glisse < 0, -glisse * recul_max, -glisse * avance_max) - avance_tige
    a_g = pied - LIBRE_AVANT_SILLON - delta                              # fin de la zone collée
    # pli à l'équilibre sans tension : r − a_g = e (externe), r − pied = libre − e (interne)
    r_pli = np.where(glisse > 0, a_g + D, 0.5 * (a_g + pied + libre))
    r_pli = np.minimum(r_pli, corps.L + 0.7 * debord + 0.3)
    deplie = r_pli <= pied + 0.05
    A0 = np.empty((nt, nphi))
    R_init = np.empty((nt, nphi))
    for j in range(nphi):
        sm = Smat[:, j]
        x0 = a_racine[j]              # la racine ne bouge pas : la peau de la tige s'étire ou plisse
        a = np.empty(nt)
        col = sm <= G[j]
        a[col] = x0 + sm[col] * (a_g[j] - x0) / G[j]
        sl = sm[~col] - G[j]
        if deplie[j]:                                      # rétracté : une seule couche
            a[~col] = a_g[j] + sl * (pied[j] - a_g[j]) / libre[j]
            ext = np.ones(nt, bool)
        else:
            if glisse > 0:                                 # pli à l'orifice
                e = D[j]
                a[~col] = np.where(sl <= e, a_g[j] + sl * (r_pli[j] - a_g[j]) / e,
                                   r_pli[j] - (sl - e) * (r_pli[j] - pied[j]) / Dint[j])
                ext = sm <= G[j] + e
            else:                                          # pli là où la peau est au repos
                e = r_pli[j] - a_g[j]
                k = libre[j] / max(e + (r_pli[j] - pied[j]), 1e-6)      # étirement uniforme
                sl = sl / k
                a[~col] = np.where(sl <= e, a_g[j] + sl, r_pli[j] - (sl - e))
                ext = sm <= G[j] + e * k
        a = np.maximum(a, x0)
        rb = corps.rayon(a, np.full(nt, phi[j]))
        env = corps.enveloppe(a, jb[j])
        dessus = F.rampe(a, pied[j] - 0.1, pied[j] + 0.3) * (~deplie[j])
        R_init[:, j] = np.where(ext, np.where(col, rb, np.maximum(env, rb)) + 0.5 * h + h * dessus,
                                rb + 0.5 * h)
        A0[:, j] = a
    # au-delà de la pointe, le rayon du corps est nul : on garde au moins le rayon de repos
    R_init = np.where(A0 > corps.L - 0.05, np.maximum(R_init, R0), R_init)
    PHI = np.broadcast_to(phi[None, :], (nt, nphi))
    X0 = np.stack([R_init * np.cos(PHI), R_init * np.sin(PHI), A0], axis=-1).reshape(-1, 3).copy()
    cible = X0.copy()

    colle = (Smat <= G[None, :]).ravel()
    aire = (2 * np.pi * np.maximum(R0, 0.1) / nphi) * dz
    inv_m = (1.0 / (DENSITE * h * aire)).ravel()
    inv_m[: 2 * nphi] = 0.0                               # base fixe
    inv_m[-2 * nphi:] = 0.0                               # attache au sillon
    k_colle = np.where(colle, ADHERENCE, 0.0)
    k_colle = np.where((Smat >= total[None, :] - ATTACHE_INTERNE).ravel(), ADHERENCE, k_colle)
    if conjoint is not None:
        t = F.transition(np.clip(Smat / GRADIENT_BASE, 0.0, 1.0)).ravel()
        k_colle = k_colle * (ADHERENCE_BASE + (1.0 - ADHERENCE_BASE) * t)

    aretes, typ = _aretes(nt, nphi)
    Q = np.stack([R0 * np.cos(PHI), R0 * np.sin(PHI), Zmat], axis=-1).reshape(-1, 3)
    repos = np.linalg.norm(Q[aretes[:, 0]] - Q[aretes[:, 1]], axis=1)
    # flexion et diagonales : repos sur le rayon non serré. Près de l'orifice, le serrage ne
    # concerne que la bande autour ; sinon, l'orifice ouvert sur la couronne, ces ressorts très
    # étirés tirent aussi le long de l'axe et plissent la peau en accordéon (anneaux)
    Q_l = np.stack([R_libre * np.cos(PHI), R_libre * np.sin(PHI), Zmat], axis=-1).reshape(-1, 3)
    repos = np.where(typ >= 2, np.linalg.norm(Q_l[aretes[:, 0]] - Q_l[aretes[:, 1]], axis=1), repos)
    larg = 2 * np.pi * np.maximum(R0.ravel()[aretes[:, 0]], 0.1) / nphi
    long_ = dz.ravel()[aretes[:, 0]]
    lg = np.where(typ == 0, long_ / repos, np.where(typ == 1, larg / repos, 1.0))
    raideur = MODULE_PIED * h * np.clip(lg, 0.1, 10.0)
    # bord de l'orifice (bande très élastique) : autour, il s'ouvre en souplesse jusqu'au rayon de
    # la peau non serrée ; sinon, retroussé derrière la couronne, il étrangle la peau (anneaux)
    ouvre = (R_libre / np.maximum(R0, 1e-6)).ravel()
    ouvre = 0.5 * (ouvre[aretes[:, 0]] + ouvre[aretes[:, 1]])
    eps_pied = np.where(typ == 0, np.maximum(EPS_PIED, (1.0 + EPS_PIED) * ouvre - 1.0), EPS_PIED)

    X = None
    if obstacle is not None:
        try:
            from ..physique import manchon
        except ImportError:                    # Warp absent : prototype
            manchon = None
        if manchon is not None:
            g = np.array([0.0, -PESANTEUR, 0.0]) if pesanteur is None else np.asarray(pesanteur, float)
            X, _ = manchon.resoudre(X0, inv_m, cible, k_colle, aretes, repos, raideur, typ,
                                    Q, h, axe, obstacle, g, 0.5 * h + MARGE, eps_pied,
                                    MOU_COMPRESSION, FLEXION, CISAILLEMENT, FROTTEMENT,
                                    grille=(nt, nphi), conjoint=conjoint)
    if X is None:
        g_a = np.linspace(corps.a0, corps.L + 4.0, 240)
        g_tab = _pesanteur_locale(axe, g_a)
        exclus = int(max(2, np.ceil(1.5 * h / max(float(ds.min()), 1e-3))))
        X = _resoudre(X0, np.zeros_like(X0), inv_m, cible, k_colle, aretes, repos, raideur, typ,
                      corps.table, corps.a0, corps.pas, len(corps.phi), g_tab, g_a[0], g_a[1] - g_a[0],
                      0.5 * h + MARGE, DT, PAS, ITERATIONS, AMORTI, FROTTEMENT, nt, nphi, h, exclus)
    X = X.reshape(nt, nphi, 3)
    # lissage léger (bruit de la résolution, pas de la physique) : autour puis le long
    for _ in range(2):
        X[:, :] = 0.25 * np.roll(X, 1, axis=1) + 0.5 * X + 0.25 * np.roll(X, -1, axis=1)
        X[1:-1] = 0.25 * X[:-2] + 0.5 * X[1:-1] + 0.25 * X[2:]

    # épaisseur : volume conservé (amincie quand la peau s'étire)
    lc = np.linalg.norm(np.roll(X, -1, axis=1) - X, axis=-1) / (2.0 * R0 * np.sin(np.pi / nphi))
    ll = np.linalg.norm(np.diff(X, axis=0), axis=-1)
    ll = np.vstack([ll, ll[-1:]]) / dz
    ep = h / np.clip(lc * ll, 0.5, 3.0)
    ep *= F.transition(np.clip(Smat / FONDU_BASE, 0.0, 1.0))
    return X, ep, muq, phi


def _debut_par_meridien(rv, piece, phi):
    """Début du manchon (cm depuis a_p) par méridien : RACINE, sauf côté ventral où la peau du
    sac part de la verge (boucle de couture de la peau unique) : le manchon commence juste
    au-dessus de la couture, avec un raccord progressif de part et d'autre."""
    debut = np.full(len(phi), RACINE)
    pu = getattr(piece, "infos", {}).get("peau_unique") if piece is not None else None
    if not pu:
        return debut
    pe = rv.infos["peau"]
    idx = pe["idx"]
    rang = np.full(int(idx.max()) + 1, -1)
    rang[idx.ravel()] = np.arange(idx.size)
    boucle = np.asarray(pu["sommets_boucle"])
    boucle = boucle[(boucle < len(rang))]
    k = rang[boucle]
    k = k[k >= 0]
    if not len(k):
        return debut
    ax = pe["axial"].ravel()[k] - float(pe["a_p"])
    ang = rv.piece.attributs["angle"][idx.ravel()[k]].astype(float) % (2 * np.pi)
    # haut de la couture par méridien du manchon, puis raccord en φ hors de la fenêtre
    d_phi = np.abs((phi[:, None] - ang[None, :] + np.pi) % (2 * np.pi) - np.pi)
    pas = 2 * np.pi / len(phi)
    haut = np.where(d_phi < 1.5 * pas, ax[None, :], -np.inf).max(axis=1)
    dedans = np.isfinite(haut)
    if not dedans.any():
        return debut
    h_max = float(haut[dedans].max())
    # haut de la couture (bord supérieur de la fenêtre), puis rampe de part et d'autre, qui reste
    # au-dessus des bords latéraux de la couture
    sommet = dedans & (haut >= 0.8 * h_max)
    ecart = np.abs((phi[:, None] - phi[sommet][None, :] + np.pi) % (2 * np.pi) - np.pi).min(axis=1)
    rampe = (h_max + DEPASSE_COUTURE) * (1.0 - F.transition(np.clip(ecart / RACCORD_COUTURE, 0.0, 1.0)))
    local = np.where(dedans, haut + DEPASSE_COUTURE, -np.inf)
    debut = np.maximum(debut, np.maximum(rampe, local))
    return np.minimum(debut, h_max + DEPASSE_COUTURE)


def _adoucir(v, largeur=4):
    """Moyenne glissante périodique (méridiens)."""
    k = np.ones(2 * largeur + 1) / (2 * largeur + 1)
    return np.convolve(np.concatenate([v[-largeur:], v, v[:largeur]]), k, mode="valid")


def _normales_grille(X):
    """Normales de la face « épithélium » d'une grille (nt, nφ, 3) périodique en φ : vers
    l'extérieur sur la peau de la tige, donc vers le corps sur le feuillet interne replié."""
    dphi = np.roll(X, -1, axis=1) - np.roll(X, 1, axis=1)
    da = np.gradient(X, axis=0)
    n = np.cross(dphi, da)
    radial = X[:6].copy()
    radial[..., 2] = 0.0
    n *= np.sign(np.sum(n[:6] * radial))
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)


def maillage(X, ep, muq, phi, axe):
    """Surface fermée du feuillet : face épithéliale (peau puis muqueuse, continue autour de
    l'orifice) à l'aller, face profonde au retour ; les deux bouts sont enfouis dans le corps.
    Renvoie (points monde, quads, muqueuse par sommet)."""
    nt, nphi, _ = X.shape
    N = _normales_grille(X)
    enfoui = np.zeros(nt)
    # base : la peau simulée rejoint la peau du corps en douceur (pas de marche visible)
    kb = int(np.clip(round(ENFOUI_BASE / PAS_RANGEE), 3, nt // 4))
    enfoui[:kb] = 0.07 * (1.0 - F.transition(np.linspace(0.0, 1.0, kb)))
    enfoui[-3:] = [0.02, 0.04, 0.06]
    radial = X.copy()
    radial[..., 2] = 0.0
    radial /= np.maximum(np.linalg.norm(radial, axis=-1, keepdims=True), 1e-12)
    Xc = X - enfoui[:, None, None] * radial
    face = Xc + 0.5 * ep[..., None] * N
    fond = Xc - 0.5 * ep[..., None] * N
    rangs = np.concatenate([face, fond[::-1]])
    m = np.concatenate([muq, muq[::-1]])
    R = len(rangs)
    rho = np.hypot(rangs[..., 0], rangs[..., 1])
    ang = np.arctan2(rangs[..., 1], rangs[..., 0])
    Pw = axe.balayer(rangs[..., 2].ravel(), rho.ravel(), ang.ravel())
    I, J = np.meshgrid(np.arange(R), np.arange(nphi), indexing="ij")
    k = lambda i, j: (i % R) * nphi + (j % nphi)       # noqa: E731
    quads = np.stack([k(I, J), k(I + 1, J), k(I + 1, J + 1), k(I, J + 1)], axis=-1).reshape(-1, 4)
    return Pw, quads, np.repeat(m, nphi)


def _quadrangles_en_contact(points, cellules, triangles_corps, index, centres, rayons):
    """Test exact des triangles après élimination par sphères, boîtes puis plans."""
    from vtkmodules.vtkCommonDataModel import vtkTriangle

    q = points[cellules]
    milieu = q.mean(axis=1)
    rayon = np.linalg.norm(q - milieu[:, None], axis=2).max(axis=1)
    # Chaque paire dont les sphères englobantes se touchent est dans cette liste.
    voisins = index.query_ball_point(milieu, rayon + rayons.max())
    tailles = np.fromiter(map(len, voisins), dtype=np.intp, count=len(q))
    if not tailles.any():
        return np.empty(0, dtype=np.intp)
    a = np.repeat(np.arange(len(q)), tailles)
    b = np.concatenate(voisins).astype(np.intp)
    proche = np.sum((milieu[a] - centres[b])**2, axis=1) <= (rayon[a] + rayons[b])**2
    a, b = a[proche], b[proche]
    bas, haut = triangles_corps.min(axis=1), triangles_corps.max(axis=1)
    boite = ((q.min(axis=1)[a] <= haut[b]) & (q.max(axis=1)[a] >= bas[b])).all(axis=1)
    a, b = a[boite], b[boite]
    t = triangles_corps[b]
    normales = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    cotes = np.einsum("ijk,ik->ij", q[a] - t[:, :1], normales)
    coupe = (cotes.min(axis=1) <= 0) & (cotes.max(axis=1) >= 0)
    touches = set()
    for i, j in zip(a[coupe], b[coupe]):
        if i in touches:
            continue
        s = q[i]
        # Les quatre triplets couvrent les deux découpages possibles de la face.
        for k in ((0, 1, 2), (0, 2, 3), (0, 1, 3), (1, 2, 3)):
            if vtkTriangle.TrianglesIntersect(s[k[0]], s[k[1]], s[k[2]], *triangles_corps[j]):
                touches.add(i)
                break
    return np.array(sorted(touches), dtype=np.intp)


def corriger_contact_distal(P, quads, X, debut, corps):
    """Projette le manchon épaissi hors de la surface triangulée du gland, en repère monde.

    Les deux faces d'un même élément reçoivent la même translation afin de conserver
    son épaisseur. Les trois rangées enfouies à chaque attache restent en place.
    """
    libre = X[:, :, 2] >= debut
    libre[:3] = False
    libre[-3:] = False
    indices = np.flatnonzero(libre)
    if not indices.size:
        return

    from scipy.spatial import cKDTree
    import pyvista as pv
    from vtkmodules.vtkFiltersCore import vtkImplicitPolyDataDistance
    from vtkmodules.vtkFiltersGeneral import vtkSampleImplicitFunctionFilter

    triangles_corps = corps.tous_triangles()
    surface = pv.PolyData.from_regular_faces(corps.points, triangles_corps)
    distance = vtkImplicitPolyDataDistance()
    distance.SetInput(surface)
    sonde = vtkSampleImplicitFunctionFilter()
    sonde.SetImplicitFunction(distance)
    sonde.ComputeGradientsOn()

    nt, nphi = libre.shape
    face, retour = P.reshape(2, nt, nphi, 3)
    fond = retour[::-1]
    milieu = (face[libre] + fond[libre]) / 2
    voisinage = cKDTree(milieu)
    epaisseur = np.linalg.norm(face[libre] - fond[libre], axis=1)
    portee = max(float(np.percentile(epaisseur, 90)) * 2, 0.1)

    def soulever(i, j, delta):
        # Étendre le déplacement aux couches voisines du même pli : un feuillet poussé
        # vers le gland ne doit pas ressortir à travers celui qui le recouvre.
        sources = np.searchsorted(indices, i * nphi + j)
        amplitude = np.linalg.norm(delta, axis=1)
        transition = max(0.15, 4 * amplitude.max())
        liens = cKDTree(milieu[sources]).sparse_distance_matrix(
            voisinage, portee + transition, output_type="coo_matrix")
        poids = 1 - F.transition(np.clip((liens.data - portee) / transition, 0, 1))
        hauteur = poids * amplitude[liens.row]
        # L'amplitude maximale réduit la marche au bord du contact. Les directions
        # voisines sont moyennées pour suivre la courbure de la pointe.
        cibles, inverse = np.unique(liens.col, return_inverse=True)
        maximum = np.zeros(len(cibles))
        np.maximum.at(maximum, inverse, hauteur)
        poids *= hauteur**3
        vecteurs = np.stack([np.bincount(inverse, weights=poids * delta[liens.row, k])
                             for k in range(3)], axis=1)
        vecteurs *= (maximum / np.maximum(np.linalg.norm(vecteurs, axis=1), 1e-30))[:, None]
        a, b = np.divmod(indices[cibles], nphi)
        face[a, b] += vecteurs
        fond[a, b] += vecteurs
        return a, b

    i, j = np.unravel_index(indices, libre.shape)
    for _ in range(4):
        paire = np.stack((face[i, j], fond[i, j]), axis=1)
        sonde.SetInputData(pv.PolyData(paire.reshape(-1, 3)))
        sonde.Update()
        sortie = pv.wrap(sonde.GetOutput())
        d = np.asarray(sortie.active_scalars).reshape(-1, 2)
        g = np.asarray(sortie.active_vectors).reshape(-1, 2, 3)
        ligne = np.arange(len(i))
        proche = d.argmin(axis=1)
        manque = MARGE - d[ligne, proche]
        touche = manque > 1e-6
        if not np.any(touche):
            break
        delta = (manque[:, None] * g[ligne, proche])[touche]
        i, j = i[touche], j[touche]
        i, j = soulever(i, j, delta)

    # Un quadrangle peut encore couper la pointe entre quatre sommets extérieurs.
    # Vérifier les deux diagonales : affichage et export peuvent trianguler différemment.
    masque = np.concatenate((libre, libre[::-1])).ravel()
    cellules = quads[masque[quads].all(axis=1)]
    if not cellules.size:
        return
    t = corps.points[triangles_corps]
    positions = P[cellules.ravel()]
    # Englober aussi le déplacement maximal des huit petites corrections ci-dessous.
    marge = 8 * MARGE
    dedans = ((t.max(axis=1) >= positions.min(axis=0) - marge) &
              (t.min(axis=1) <= positions.max(axis=0) + marge)).all(axis=1)
    t = t[dedans]
    if not len(t):
        return
    centres = t.mean(axis=1)
    rayons = np.linalg.norm(t - centres[:, None], axis=2).max(axis=1)
    index = cKDTree(centres)
    candidates = cellules
    for _ in range(8):
        touches = _quadrangles_en_contact(P, candidates, t, index, centres, rayons)
        if not len(touches):
            break
        noeuds = np.unique(candidates[touches])
        sonde.SetInputData(pv.PolyData(P[noeuds]))
        sonde.Update()
        sortie = pv.wrap(sonde.GetOutput())
        # Une seule correction par paire de sommets correspondants.
        rang, meridien = np.divmod(noeuds, nphi)
        materiel = np.minimum(rang, 2 * nt - 1 - rang) * nphi + meridien
        ordre = np.argsort(sortie.active_scalars)
        ids, position = np.unique(materiel[ordre], return_index=True)
        i, j = np.divmod(ids, nphi)
        delta = MARGE * np.asarray(sortie.active_vectors)[ordre[position]]
        i, j = soulever(i, j, delta)
        deplaces = np.concatenate((i * nphi + j, (2 * nt - 1 - i) * nphi + j))
        candidates = cellules[np.isin(cellules, deplaces).any(axis=1)]


def coordonnees_materielles(X, phi):
    """Coordonnées matérielles des sommets de `maillage` (même ordre) : abscisse le long de la
    peau au repos (cm, comptée comme l'attribut « axial » du corps depuis la base du manchon)
    et angle autour de l'axe (comme l'attribut « angle »). Un point de peau les garde quand le
    prépuce glisse : les textures de peau le suivent (rendu/peau.py)."""
    nt, nphi, _ = X.shape
    s_face = float(np.mean(X[0, :, 2])) + PAS_RANGEE * np.arange(nt)
    s = np.concatenate([s_face, s_face[::-1]])                  # face épithéliale, face profonde
    return np.repeat(s, nphi), np.tile(np.asarray(phi, dtype=float), 2 * nt)


def ajouter(piece, P, quads, muq, region_prepuce, materielles=None):
    """Ajoute le manchon à la pièce : attributs repris du sommet du corps le plus proche.
    `materielles` : (abscisse, angle) de coordonnees_materielles ; le corps n'en a pas (NaN)."""
    from scipy.spatial import cKDTree
    from .maillage import aire_volume
    n0 = len(piece.points)
    _, plus_proche = cKDTree(piece.points).query(P)
    att = {}
    for cle, val in piece.attributs.items():
        att[cle] = np.concatenate([val, val[plus_proche]])
    att["region"][n0:] = region_prepuce
    if "poids_gland" in att:
        att["poids_gland"][n0:] = 0.0
    att["muqueuse"] = np.concatenate([piece.attributs.get("muqueuse", np.zeros(n0)), muq])
    if materielles is not None:
        for cle, v in zip(("materiel_s", "materiel_phi"), materielles):
            att[cle] = np.concatenate([piece.attributs.get(cle, np.full(n0, np.nan)), v])
    # orientation : volume positif
    from .maillage import Piece
    essai = Piece("manchon", P, quads, np.zeros((0, 3), dtype=np.int64))
    if aire_volume(essai)[1] < 0:
        quads = quads[:, ::-1]
    piece.points = np.concatenate([piece.points, P])
    piece.quads = np.concatenate([piece.quads, quads + n0])
    piece.attributs = att
    if piece.uv is not None and piece.quads_uv is not None:
        m0 = len(piece.uv)
        piece.uv = np.concatenate([piece.uv, np.zeros((len(P), 2))])
        piece.quads_uv = np.concatenate([piece.quads_uv, quads + m0])
    piece.calculer_normales()
    return piece
