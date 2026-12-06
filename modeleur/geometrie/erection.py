"""Érection partielle : modèle physique réduit. Voir docs/anatomie_physique.md, § 3 et § 6.

Les paramètres visibles décrivent l'état érigé (100 %). Ce module calcule, pour un taux
d'érection e, des paramètres « apparents » que le moteur géométrique construit tels quels,
plus un profil d'axe imposé (la tige qui plie sous son poids).

1. Pression intracaverneuse
---------------------------
    P(e) = P_repos + (P_érection − P_repos) · e^γ      (γ = 2,2 ; 8 → 100 mmHg)
Au-delà de 100 % (phase rigide, muscles de la racine), P monte jusqu'à 250 mmHg à 120 %.
Le corps spongieux et le gland restent à ≈ 0,4 P (plus en phase rigide).

2. Paroi souple puis bloquée (albuginée)
----------------------------------------
Pour chaque section de rayon au repos r₀, l'équilibre de Laplace dans le sens circulaire est
    P · r₀ · λ = T(λ),     T(λ) = P_repos·r₀ + K (λ − 1)                si λ ≤ λ_v,
                          T(λ) = P_repos·r₀ + K (λ_v − 1) + κK (λ − λ_v)  au-delà,
λ étant l'étirement depuis le repos et λ_v = 1 / (rapport repos/érection) l'étirement de
verrouillage (collagène déplié). K est choisi pour qu'une section moyenne se verrouille à
P_v ≈ 35 mmHg (le volume est gagné à basse pression, puis la pression monte à volume presque
constant) ; κ = 150 rend le verrou raide. Les petites sections se verrouillent plus tard
(Laplace). Le sens longitudinal suit la même loi avec la tension P·r/2 et son propre rapport.
Les tailles sont normalisées par leur valeur à 100 % : la forme érigée est exacte.

3. Poutre sous gravité
----------------------
La tige est une poutre discrète (angles θ_j de ses segments par rapport à l'horizontale) :
    E = Σ ½ c_j (u_j − u*_j)² + g Σ m_i y_i + pénalité de courbure,
u_j = θ_j − θ_{j−1} (u_0 : rotation à la racine), c_j = EI_j / h_j, c_0 = raideur de la racine
(racines sous pression + ligament suspenseur). EI = E_eff(e) · I, E_eff passant de la raideur
d'un tissu mou (≈ 8 kPa) à celle d'un tube sous pression (≈ 3 MPa) avec la pression et le
verrouillage. Les courbures au repos u* sont choisies pour qu'à 100 % l'équilibre redonne
exactement l'axe des paramètres (élévation et flexions) ; elles s'effacent quand la paroi se
déverrouille (la courbure vient de l'asymétrie de l'albuginée bloquée). Minimisation L-BFGS
avec gradient exact ; la pénalité garde un rayon de courbure supérieur à celui de la section.

4. Peau et prépuce
------------------
La peau garde sa longueur : quand la tige raccourcit, elle avance. Le recul du bourrelet se
résorbe d'abord, puis le prépuce couvre le gland.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from .fonctions import rampe

P_REPOS, P_ERECTION, P_RIGIDE = 8.0, 100.0, 250.0      # mmHg
GAMMA = 2.2
P_VERROU_CIRC, P_VERROU_LONG = 35.0, 45.0               # mmHg
KAPPA = 150.0
RHO = 1050.0                                            # kg/m³
G = 9.81
E_MOU, E_RIGIDE = 8.0e3, 3.0e6                          # Pa (tissu érectile flasque ≈ quelques kPa)
S_SOUDURE = 0.02                                        # m : jonction péno-scrotale
K_RACINE, K_LIGAMENT = 3.0, 0.008                        # N·m/rad


@dataclass
class EtatErection:
    taux: float
    pression: float                 # mmHg, corps caverneux
    pression_spongieux: float
    rigidite: float                 # 0 (mou) → 1 (érection complète), > 1 en phase rigide
    verrouillage: float             # fraction de l'étirement de verrouillage atteinte (moyenne)
    echelles: dict = field(default_factory=dict)
    profil: tuple | None = None     # (s, tangage) imposé à l'axe


def pression(taux):
    e = taux / 100.0
    if e <= 1.0:
        return P_REPOS + (P_ERECTION - P_REPOS) * max(e, 0.0) ** GAMMA
    return P_ERECTION + (P_RIGIDE - P_ERECTION) * min((e - 1.0) / 0.2, 1.0)


def etirement(P, r0, lam_v, P_v, r_moy):
    """Étirement λ ≥ 1 d'une paroi souple puis bloquée sous la pression P (Laplace)."""
    r0 = np.asarray(r0, float)
    K = r_moy * (lam_v * P_v - P_REPOS) / (lam_v - 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mou = (K - P_REPOS * r0) / (K - P * r0)
    mou = np.where((K > P * r0) & (mou <= lam_v), mou, np.inf)
    A = P_REPOS * r0 + K * (lam_v - 1.0)
    bloque = (KAPPA * K * lam_v - A) / (KAPPA * K - P * r0)
    return np.where(np.isfinite(mou), mou, np.maximum(bloque, lam_v))


def _echelle(P, r_erige, rapport, P_v, axial=False):
    """Échelle (taille / taille érigée) de sections de rayon érigé r_erige sous la pression P."""
    r_erige = np.asarray(r_erige, float)
    lam_v = 1.0 / rapport
    r0 = rapport * r_erige
    r_moy = float(np.mean(r0))
    if axial:          # tension longitudinale P r / 2, avec r le rayon courant (≈ verrouillé)
        r0, r_moy = 0.5 * r0 * lam_v, 0.5 * r_moy * lam_v
    lam = etirement(P, r0, lam_v, P_v, r_moy)
    lam_e = etirement(max(P, P_ERECTION), r0, lam_v, P_v, r_moy)
    verrou = np.clip((lam - 1.0) / (lam_v - 1.0), 0.0, 1.0)
    return lam / lam_e, verrou


# =========================================================================== poutre
def _externe(u, h, m, obstacle=None, rayons=None):
    """Énergie de la pesanteur et du contact avec le scrotum, et son gradient par rapport à u.

    `obstacle` = (y_c, z_c, A_y, A_z) : ellipse du scrotum dans le plan sagittal (m) ; la ligne
    médiane de la tige en reste écartée de son rayon (`rayons`, m) par une pénalité.
    """
    th = np.cumsum(u)
    sth, cth = np.sin(th), np.cos(th)
    y = np.concatenate([[0.0], np.cumsum(sth * h)[:-1]]) + 0.5 * sth * h
    # près de la racine, la peau du scrotum est soudée à la face ventrale de la tige (jonction
    # péno-scrotale) : ce n'est pas un appui, le contact commence au-delà
    soude = rampe(np.cumsum(h) - 0.5 * h, S_SOUDURE, S_SOUDURE + 0.01)
    E = G * np.sum(m * y)
    apres = np.concatenate([np.cumsum(m[::-1])[::-1][1:], [0.0]])
    g_th = G * cth * h * (apres + 0.5 * m)
    if obstacle is not None and not isinstance(obstacle, tuple):
        # vrai sac simulé : distance signée à sa silhouette sagittale
        k_contact = 20.0 * G * float(np.sum(m)) * float(np.sum(h))
        z = np.concatenate([[0.0], np.cumsum(cth * h)[:-1]]) + 0.5 * cth * h
        pen, dpy, dpz = obstacle.contact(y, z, rayons)
        pen = pen * soude
        E += 0.5 * k_contact * np.sum(pen**2)
        Fy, Fz = k_contact * pen * dpy, k_contact * pen * dpz
        apres_y = np.concatenate([np.cumsum(Fy[::-1])[::-1][1:], [0.0]]) + 0.5 * Fy
        apres_z = np.concatenate([np.cumsum(Fz[::-1])[::-1][1:], [0.0]]) + 0.5 * Fz
        g_th = g_th + h * (cth * apres_y - sth * apres_z)
    elif obstacle is not None:
        k_contact = 20.0 * G * float(np.sum(m)) * float(np.sum(h))
        yc, zc, Ay, Az = obstacle
        z = np.concatenate([[0.0], np.cumsum(cth * h)[:-1]]) + 0.5 * cth * h
        ay_, az_ = Ay + rayons, Az + rayons
        dy, dz = (y - yc) / ay_, (z - zc) / az_
        rr = np.sqrt(dy**2 + dz**2)
        pen = np.maximum(1.0 - rr, 0.0) * soude
        E += 0.5 * k_contact * np.sum(pen**2)
        # dE/dy_i, dE/dz_i puis report sur les angles (y_i, z_i dépendent des θ_j, j ≤ i)
        k = -k_contact * pen / np.maximum(rr, 1e-9)
        Fy, Fz = k * dy / ay_, k * dz / az_
        apres_y = np.concatenate([np.cumsum(Fy[::-1])[::-1][1:], [0.0]]) + 0.5 * Fy
        apres_z = np.concatenate([np.cumsum(Fz[::-1])[::-1][1:], [0.0]]) + 0.5 * Fz
        g_th = g_th + h * (cth * apres_y - sth * apres_z)
    return E, np.cumsum(g_th[::-1])[::-1]


def _poutre(h, m, EI, k0, u_repos, kmax, obstacle=None, rayons=None):
    """Équilibre de la poutre discrète ; renvoie les incréments d'angle u (rad)."""
    c = np.concatenate([[k0], EI[1:] / h[1:]])
    c_pen = 50.0 * c.max()
    hk = h * kmax
    hk[0] = np.inf             # rotation à la racine (ligament) : le raccord étale ensuite le coude
    # énergies de l'ordre du millijoule : mise à l'échelle pour les critères d'arrêt
    echelle = 1.0 / max(float(np.sum(c)) * 1e-3, 1e-12)

    def f(u):
        exc = np.maximum(np.abs(u) - hk, 0.0)
        E_ext, g_ext = _externe(u, h, m, obstacle, rayons)
        E = 0.5 * np.sum(c * (u - u_repos) ** 2) + E_ext + 0.5 * c_pen * np.sum(exc**2)
        grad = c * (u - u_repos) + g_ext + c_pen * exc * np.sign(u)
        return E * echelle, grad * echelle

    res = minimize(f, u_repos.copy(), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=2000, ftol=1e-14, gtol=1e-10))
    return res.x


# =========================================================================== état apparent
def _a_p(p):
    so, ep = p.socle, p.epaisseurs
    if so.present:
        return so.rayon_raccord
    r_p = 0.25 * (ep.dorsale_proximale + ep.ventrale_proximale + p.largeurs.proximale)
    return min(0.4, 0.3 * r_p)


def _sections(p, s, ventral=False):
    """Demi-hauteur moyenne (ou épaisseur ventrale si `ventral`), demi-largeur (cm) de la tige aux
    abscisses s (interpolation linéaire par les plans, gland ensuite)."""
    ax, ep, la = p.axe, p.epaisseurs, p.largeurs
    a_p = _a_p(p)
    noeuds = [0.0, a_p, a_p + ax.longueur_proximale, a_p + ax.longueur_proximale + ax.longueur_intermediaire]
    hd = [ep.dorsale_proximale, ep.dorsale_proximale, ep.dorsale_intermediaire, ep.dorsale_distale]
    hv = [ep.ventrale_proximale, ep.ventrale_proximale, ep.ventrale_intermediaire, ep.ventrale_distale]
    w = [la.proximale, la.proximale, la.intermediaire, la.distale]
    b = 0.5 * (np.interp(s, noeuds, hd) + np.interp(s, noeuds, hv))
    a = 0.5 * np.interp(s, noeuds, w)
    if ventral:
        b = np.interp(s, noeuds, hv)
    fin = noeuds[-1] + ax.longueur_precoronale
    gl = s > fin
    if gl.any():                         # gland : se referme vers la pointe
        L = fin + p.gland.longueur
        t = np.clip((s[gl] - fin) / max(L - fin, 1e-6), 0.0, 1.0)
        f = np.sqrt(np.clip(1.0 - t**2, 0.05, 1.0))
        b[gl] *= f
        a[gl] *= f
    return b, a


def appliquer_erection(p, sac=None, contact3d=None, pesanteur=None, depart=None):
    """Renvoie (paramètres apparents, EtatErection). À 100 %, les paramètres sont rendus tels quels.
    `sac` : silhouette du scrotum simulé (couplage.Silhouette) ; sinon une ellipse estimée.
    `contact3d` (physique.tige.Contact) et `pesanteur` (cm/s², repère du modèle) : la tige est
    alors une poutre en trois dimensions contre les vrais obstacles (cœur physique)."""
    er = p.erection
    taux = float(er.taux)
    P = pression(taux)
    if abs(taux - 100.0) < 1e-9:
        return p, EtatErection(taux, P, 0.4 * P, 1.0, 1.0)
    from .axe import construire_axe

    q = p.copie()
    ax, ep, la, cp, g = q.axe, q.epaisseurs, q.largeurs, q.coupe, q.gland
    tonus = 1.0 - 0.12 * er.tonus
    k_c = float(np.clip(er.rapport_circonference * tonus, 0.4, 0.99))
    k_l = float(np.clip(er.rapport_longueur * tonus, 0.3, 0.99))
    k_g = float(np.clip(er.rapport_gland * (1.0 - 0.05 * er.tonus), 0.5, 0.99))
    an = p.anatomie
    e_env = an.epaisseur_peau + an.epaisseur_buck

    # ---------------------------------------------------------------- sections et longueurs
    r_plans = np.array([0.25 * (ep.dorsale_proximale + ep.ventrale_proximale + la.proximale),
                        0.25 * (ep.dorsale_intermediaire + ep.ventrale_intermediaire + la.intermediaire),
                        0.25 * (ep.dorsale_distale + ep.ventrale_distale + la.distale)])
    s_r, verrou = _echelle(P, r_plans - e_env, k_c, P_VERROU_CIRC)
    r_seg = np.array([0.5 * (r_plans[0] + r_plans[1]), 0.5 * (r_plans[1] + r_plans[2]), r_plans[2]])
    s_a, _ = _echelle(P, r_seg - e_env, k_l, P_VERROU_LONG, axial=True)
    Ps = 0.4 * P if taux <= 100 else 0.4 * P_ERECTION + 0.8 * (P - P_ERECTION)
    s_g = k_g + (1.0 - k_g) * min(Ps / (0.4 * P_ERECTION), 1.0) ** 0.7
    if taux > 100:
        s_g = 1.0 + 0.05 * min((taux - 100.0) / 20.0, 1.0)
    rig = np.clip((P - P_REPOS) / (P_ERECTION - P_REPOS), 0.0, None) ** 1.5 * float(np.mean(verrou)) ** 2
    lock = float(np.mean(verrou))

    def rad(h, k):
        return e_env + (h - e_env) * s_r[k]

    L_avant = ax.longueur_proximale + ax.longueur_intermediaire + ax.longueur_precoronale
    for k, suffixe in enumerate(("proximale", "intermediaire", "distale")):
        setattr(ep, f"dorsale_{suffixe}", rad(getattr(ep, f"dorsale_{suffixe}"), k))
        setattr(ep, f"ventrale_{suffixe}", rad(getattr(ep, f"ventrale_{suffixe}"), k))
        setattr(la, suffixe, 2.0 * rad(0.5 * getattr(la, suffixe), k))
    ax.longueur_proximale *= s_a[0]
    ax.longueur_intermediaire *= s_a[1]
    ax.longueur_precoronale *= s_a[2]
    # la courbure vient de l'albuginée bloquée : elle s'efface quand la paroi se déverrouille
    ax.flexion_proximale *= lock
    ax.flexion_distale *= lock
    sm = float(np.mean(s_r))
    cp.decalage_spongieux *= sm
    cp.rayon_spongieux *= min(s_g, 1.0)
    for nom in ("rayon_coronal", "rayon_apical", "longueur", "saillie_couronne", "creux_dorsal",
                "profondeur_sillon", "largeur_sillon", "obliquite_couronne"):
        setattr(g, nom, getattr(g, nom) * s_g)
    # paroi de l'albuginée plus épaisse quand elle est repliée
    q.anatomie.albuginee_dorsale = min(an.albuginee_dorsale / sm, 0.4)
    q.anatomie.albuginee_ventrale = min(an.albuginee_ventrale / sm, 0.3)
    d = q.details
    d.veines_saillie *= 0.4 + 0.6 * min(taux / 100.0, 1.0)
    # peau : sa longueur est conservée, le surplus avance vers le gland
    pr = q.prepuce
    surplus = L_avant - (ax.longueur_proximale + ax.longueur_intermediaire + ax.longueur_precoronale)
    if pr.present and surplus > 0:
        recul = pr.recul * (1.0 - pr.couverture)
        pris = min(recul, surplus)
        pr.recul = max(pr.recul - pris / max(1.0 - pr.couverture, 1e-6), 0.0) if pr.couverture < 1 else pr.recul
        besoin = (1.0 - pr.couverture) * max(0.8 * g.longueur, 0.5)
        pr.couverture = float(np.clip(pr.couverture + (surplus - pris) / max(0.8 * g.longueur, 0.5), 0.0, 1.0))
        # au-delà du gland entièrement couvert, le surplus allonge le bout du prépuce (en cône)
        reste = max(surplus - pris - besoin, 0.0)
        pr.debord = float(min(pr.debord + 0.6 * reste, 2.5))
        # passé le plus large du gland, l'anneau élastique du prépuce flasque se referme sur la
        # pointe au lieu de s'arrêter juste avant (bout tronqué)
        fermeture = rampe(pr.couverture, 0.6, 0.85) * (1.0 - lock)
        pr.couverture = float(pr.couverture + (1.0 - pr.couverture) * fermeture)

    # ---------------------------------------------------------------- poutre sous gravité
    po = q.posture
    n = 48
    L1 = _a_p(p) + L_avant + p.gland.longueur
    Le = _a_p(q) + ax.longueur_proximale + ax.longueur_intermediaire + ax.longueur_precoronale + g.longueur
    r_base1 = max(p.epaisseurs.dorsale_proximale, p.epaisseurs.ventrale_proximale, 0.5 * p.largeurs.proximale)
    axe1, _ = construire_axe(p.posture, L1, L1, r_base1, n=1024,
                             flexion=(_a_p(p), p.axe.longueur_proximale, p.axe.longueur_intermediaire,
                                      p.axe.flexion_proximale, p.axe.flexion_distale))
    s1 = np.linspace(0.0, L1, n + 1)
    se = np.linspace(0.0, Le, n + 1)
    m1, me = 0.5 * (s1[1:] + s1[:-1]), 0.5 * (se[1:] + se[:-1])
    th1 = np.interp(m1, axe1.s, axe1.tangage)
    u1 = np.diff(np.concatenate([[0.0], th1]))
    h1, he = np.diff(s1) / 100.0, np.diff(se) / 100.0

    def proprietes(pp, s_mil, h, E, k0):
        b, a = _sections(pp, s_mil)
        b, a = b / 100.0, a / 100.0
        m = RHO * np.pi * a * b * h
        I = np.pi / 4.0 * a * b**3
        # courbure maximale : le rayon de courbure reste plus grand que le plus grand rayon de
        # la section (épaisseur ventrale ou demi-largeur), sinon la surface se recoupe
        r_max = np.maximum(_sections(pp, s_mil, ventral=True)[0] / 100.0, a)
        kmax = 0.8 / np.maximum(r_max, 1e-3)
        return m, E * I, k0, kmax

    obstacle = None
    if p.scrotum.present:
        from .scrotum import _geometrie_lobes
        _, _, ay_s, az_s, _ = _geometrie_lobes(p.scrotum)
        sc = p.scrotum
        yc = -(p.epaisseurs.ventrale_proximale + 0.7 * ay_s + sc.abaissement) - 0.15 * ay_s * sc.relachement
        zc = 0.55 * az_s + sc.avancee
        obstacle = (yc / 100.0, zc / 100.0, (1.05 + 0.2 * sc.relachement) * ay_s / 100.0, az_s / 100.0)
    # courbures au repos : à 100 %, pesanteur et contact sont équilibrés sur l'axe des paramètres
    m_1, EI_1, k0_1, kmax_1 = proprietes(p, m1, h1, E_RIGIDE, K_LIGAMENT + K_RACINE)
    c1 = np.concatenate([[k0_1], EI_1[1:] / h1[1:]])
    rayons1 = _sections(p, m1, ventral=True)[0] / 100.0
    u_repos1 = u1 + _externe(u1, h1, m_1, obstacle, rayons1)[1] / c1
    E_e = E_MOU + (E_RIGIDE - E_MOU) * rig
    m_e, EI_e, k0_e, kmax_e = proprietes(q, me, he, E_e, K_LIGAMENT + K_RACINE * rig)
    u_repos = lock * u_repos1
    rayons = _sections(q, me, ventral=True)[0] / 100.0     # face ventrale tournée vers le sac
    appui = sac if sac is not None else obstacle
    u = _poutre(he, m_e, EI_e, k0_e, u_repos, kmax_e, appui, rayons)
    # Référence : la même poutre à 100 %, contre les mêmes appuis. Le profil rendu est celui des
    # paramètres plus l'écart de la poutre à cette référence : exactement celui des paramètres
    # en approchant 100 % (u_repos1 n'équilibre la forme qu'avec l'appui estimé). La correction
    # suit le verrou de la paroi, comme la courbure de repos (u_repos) : au repos, c'est la
    # pesanteur qui fait la forme, la poutre seule compte.
    th_ref = np.cumsum(_poutre(h1, m_1, EI_1, k0_1, u_repos1, kmax_1, appui, rayons1))
    psi_ref = 0.0
    psi = None
    increments = None
    if contact3d is not None:
        from ..physique.tige import equilibre
        c_e = np.concatenate([[k0_e], EI_e[1:] / he[1:]])
        hk = he * kmax_e
        hk[0] = np.inf
        soude = rampe(np.cumsum(he) - 0.5 * he, S_SOUDURE, S_SOUDURE + 0.01)
        g3 = np.array([0.0, -G, 0.0]) if pesanteur is None else np.asarray(pesanteur, float) / 100.0
        u, q_lacet = equilibre(he, m_e, c_e, u_repos, hk, _sections(q, me)[1] / 100.0, rayons, g3,
                               contact3d, soude, u0=u if depart is None else depart[0],
                               q0=None if depart is None else depart[1])
        psi = np.cumsum(q_lacet)
        hk1 = h1 * kmax_1
        hk1[0] = np.inf
        u_r, q_r = equilibre(h1, m_1, c1, u_repos1, hk1, _sections(p, m1)[1] / 100.0, rayons1, g3,
                             contact3d, rampe(np.cumsum(h1) - 0.5 * h1, S_SOUDURE, S_SOUDURE + 0.01),
                             u0=u_repos1)
        th_ref, psi_ref = np.cumsum(u_r), np.cumsum(q_r)
        increments = (u, q_lacet)
    th = np.cumsum(u)
    th_ref = th1 + lock * (th_ref - th1)
    psi_ref = lock * psi_ref
    # Le profil des paramètres (raccord d'élévation compris) plus l'écart de la poutre à son
    # équilibre de 100 % ; l'écart s'installe sur une longueur de raccord au moins égale à
    # 1,6 rayon de base : le coude à la racine reste plus large que la section.
    r_b = max(ep.dorsale_proximale, ep.ventrale_proximale, 0.5 * la.proximale)
    s_prof = np.linspace(0.0, Le + 0.5, 400)
    t_ref = np.interp(np.minimum(s_prof * L1 / Le, L1), axe1.s, axe1.tangage)
    hv_, a_ = _sections(q, s_prof, ventral=True)
    k_lim = 0.85 / np.maximum(np.maximum(hv_, a_), 0.3)       # 1/cm
    s_rac = 0.6                # la poutre respecte déjà la courbure limite : raccord court
    for _ in range(6):        # raccord allongé tant que le coude reste plus serré que la section
        ecart = np.interp(s_prof, me, th - th_ref) * rampe(s_prof, 0.0, s_rac)
        t_prof = t_ref + ecart
        if np.all(np.abs(np.gradient(t_prof, s_prof)) <= k_lim):
            break
        s_rac *= 1.3
    po.azimut *= lock
    po.courbure_laterale *= lock
    q._tangage = (s_prof, t_prof)
    if psi is not None:
        q._lacet = (s_prof, np.interp(s_prof, me, psi - psi_ref) * rampe(s_prof, 0.0, s_rac))
    etat = EtatErection(taux, P, Ps, float(rig), lock,
                        echelles={"sections": s_r.tolist(), "longueurs": s_a.tolist(), "gland": s_g},
                        profil=(s_prof, t_prof))
    etat.increments = increments      # départ de la passe suivante du couplage (même bassin)
    return q, etat
