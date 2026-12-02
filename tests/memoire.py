"""Mémoire du processus pour les essais d'endurance, sans le tas du pilote OpenGL.

Le pilote OpenGL NVIDIA (nvoglv64.dll) garde, dans une réservation privée qui peut atteindre
1 Gio, des copies en mémoire système des tampons envoyés à la carte graphique. Selon des
conditions extérieures au programme (charge de la carte, autres applications), ce tas grimpe
de quelques dizaines de Mo à plusieurs centaines et ne rend jamais la mémoire : à code
identique, l'essai d'endurance de l'interface mesurait de +60 à +800 Mo. Ce n'est pas une
fuite du programme : on retire donc ce tas de la mesure, pour que l'essai reste sensible aux
vraies fuites (Python, NumPy, VTK, Numba, Qt).

On reconnaît le tas du pilote ainsi : une allocation privée réservée d'au moins 256 Mo (ni un
tas Windows ni un tampon d'OpenBLAS, réservés par tranches de 32 Mo) vers laquelle pointent
les données d'un module de pilote OpenGL.
"""
from __future__ import annotations

import ctypes
import os

if os.name == "nt":
    from ctypes import wintypes as W

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _psapi = ctypes.WinDLL("psapi")

    class _MBI(ctypes.Structure):
        _fields_ = [("BaseAddress", ctypes.c_void_p), ("AllocationBase", ctypes.c_void_p),
                    ("AllocationProtect", W.DWORD), ("PartitionId", W.WORD), ("RegionSize", ctypes.c_size_t),
                    ("State", W.DWORD), ("Protect", W.DWORD), ("Type", W.DWORD)]

    class _PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

    class _MODINFO(ctypes.Structure):
        _fields_ = [("lpBaseOfDll", ctypes.c_void_p), ("SizeOfImage", W.DWORD), ("EntryPoint", ctypes.c_void_p)]

    _k32.VirtualQuery.argtypes = [ctypes.c_void_p, ctypes.POINTER(_MBI), ctypes.c_size_t]
    _k32.VirtualQuery.restype = ctypes.c_size_t
    _k32.GetCurrentProcess.restype = W.HANDLE
    _k32.GetProcessHeaps.argtypes = [W.DWORD, ctypes.POINTER(W.HANDLE)]
    _psapi.GetProcessMemoryInfo.argtypes = [W.HANDLE, ctypes.POINTER(_PMC), W.DWORD]
    _psapi.EnumProcessModules.argtypes = [W.HANDLE, ctypes.POINTER(W.HMODULE), W.DWORD, ctypes.POINTER(W.DWORD)]
    _psapi.GetModuleBaseNameW.argtypes = [W.HANDLE, W.HMODULE, W.LPWSTR, W.DWORD]
    _psapi.GetModuleInformation.argtypes = [W.HANDLE, W.HMODULE, ctypes.POINTER(_MODINFO), W.DWORD]

PILOTES_OPENGL = ("nvoglv64.dll", "atio6axx.dll", "ig9icd64.dll", "ig75icd64.dll", "igxelpicd64.dll")
RESERVATION_MIN = 256 * 2**20


def _allocations_privees():
    """{base d'allocation: [octets réservés, octets engagés]} des allocations privées."""
    m = _MBI()
    a, out = 0, {}
    while a < (1 << 47) and _k32.VirtualQuery(ctypes.c_void_p(a), ctypes.byref(m), ctypes.sizeof(m)):
        if m.Type == 0x20000 and m.State in (0x1000, 0x2000):          # MEM_PRIVATE, engagé ou réservé
            t = out.setdefault(m.AllocationBase, [0, 0])
            t[0] += m.RegionSize
            if m.State == 0x1000:
                t[1] += m.RegionSize
        a = (m.BaseAddress or 0) + m.RegionSize
    return out


def _pointeurs_des_pilotes(bornes):
    """Bases parmi `bornes` [(début, fin, base)] vers lesquelles pointent les données d'un pilote."""
    import numpy as np
    h = _k32.GetCurrentProcess()
    mods = (W.HMODULE * 4096)()
    besoin = W.DWORD()
    _psapi.EnumProcessModules(h, mods, ctypes.sizeof(mods), ctypes.byref(besoin))
    nom = ctypes.create_unicode_buffer(260)
    trouvees = set()
    for mod in mods[:besoin.value // ctypes.sizeof(W.HMODULE)]:
        _psapi.GetModuleBaseNameW(h, mod, nom, 260)
        if nom.value.lower() not in PILOTES_OPENGL:
            continue
        mi = _MODINFO()
        _psapi.GetModuleInformation(h, mod, ctypes.byref(mi), ctypes.sizeof(mi))
        a, fin, m = mi.lpBaseOfDll, mi.lpBaseOfDll + mi.SizeOfImage, _MBI()
        while a < fin and _k32.VirtualQuery(ctypes.c_void_p(a), ctypes.byref(m), ctypes.sizeof(m)):
            t = min(m.RegionSize, fin - a)
            if m.State == 0x1000 and m.Protect in (0x04, 0x08) and t >= 8:     # données modifiables
                v = np.frombuffer(ctypes.string_at(a, t - t % 8), np.uint64)
                for debut, limite, base in bornes:
                    if base not in trouvees and ((v >= debut) & (v < limite)).any():
                        trouvees.add(base)
            a = m.BaseAddress + m.RegionSize
    return trouvees


def tas_pilote_opengl_mo() -> float:
    """Mémoire engagée (Mo) des tas du pilote OpenGL (0 hors Windows ou sans pilote reconnu)."""
    if os.name != "nt":
        return 0.0
    n = _k32.GetProcessHeaps(0, None)
    tas = (W.HANDLE * (n + 16))()
    n = _k32.GetProcessHeaps(n + 16, tas)
    tas = set(tas[:n])
    allocs = _allocations_privees()
    grandes = [(b, b + r, b) for b, (r, _) in allocs.items() if r >= RESERVATION_MIN and b not in tas]
    if not grandes:
        return 0.0
    return sum(allocs[b][1] for b in _pointeurs_des_pilotes(grandes)) / 2**20


def memoire_privee_mo() -> float:
    """Mémoire privée engagée du processus (Mo), sans le tas du pilote OpenGL.

    La mémoire engagée (et non le jeu de travail) : Windows peut retirer des pages du jeu de
    travail à tout moment, ce qui brouillait la mesure."""
    if os.name != "nt":
        return 0.0
    c = _PMC()
    c.cb = ctypes.sizeof(_PMC)
    _psapi.GetProcessMemoryInfo(_k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return c.PagefileUsage / 2**20 - tas_pilote_opengl_mo()
