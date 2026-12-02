"""Performances et stabilité mémoire du moteur géométrique.

Lancer avec -s pour voir le tableau des temps :
    python -m pytest tests/test_performance.py -s
"""
import ctypes
import gc
import os
import random
import time

import numpy as np

from modeleur import parametres as P
from modeleur.geometrie import construire_modele


def memoire_processus_mo():
    """Mémoire de travail du processus (Windows), en Mo ; 0 si indisponible."""
    if os.name != "nt":
        return 0.0

    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    fonction = ctypes.windll.psapi.GetProcessMemoryInfo
    fonction.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
    fonction(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return c.WorkingSetSize / 2**20


def _temps(p, n=8):
    construire_modele(p)
    d = []
    for _ in range(n):
        t = time.perf_counter()
        m = construire_modele(p)
        d.append((time.perf_counter() - t) * 1000)
    return float(np.median(d)), m.nb_sommets


def test_temps_par_resolution():
    print("\nRésolution (points × sections)   sommets     médiane")
    resultats = {}
    for na, nt, ns in ((64, 130, 20), (96, 200, 32), (128, 260, 40), (192, 400, 64), (256, 520, 96)):
        p = P.Parametres()
        p.maillage.resolution_angulaire, p.maillage.resolution_axiale, p.maillage.resolution_scrotum = na, nt, ns
        ms, nb = _temps(p)
        resultats[(na, nt)] = ms
        print(f"  {na:4d} × {nt:4d}                  {nb:8d}   {ms:7.1f} ms")
    # l'aperçu (moitié de la résolution par défaut) doit rester fluide
    assert resultats[(64, 130)] < 60
    assert resultats[(128, 260)] < 250


def test_pas_de_fuite_memoire():
    rng = random.Random(1)
    p = P.Parametres()
    # une fuite se voit aussi bien en basse résolution, en ~2 min au lieu de ~7
    p.maillage.resolution_angulaire, p.maillage.resolution_axiale = 64, 130
    p.maillage.resolution_scrotum = 20

    def varier():
        p.axe.longueur_proximale = rng.uniform(2, 10)
        p.axe.flexion_proximale = rng.uniform(-60, 40)
        p.axe.flexion_distale = rng.uniform(-40, 40)
        p.prepuce.couverture = rng.uniform(0, 1)

    # échauffement avec des réglages variés : les caches bornés se remplissent ici, pas pendant
    # la mesure
    for _ in range(30):
        varier()
        construire_modele(p)
    gc.collect()
    avant = memoire_processus_mo()
    for i in range(300):
        varier()
        construire_modele(p)
    gc.collect()
    apres = memoire_processus_mo()
    print(f"\nMémoire avant {avant:.0f} Mo, après 300 reconstructions {apres:.0f} Mo")
    assert apres - avant < 60
