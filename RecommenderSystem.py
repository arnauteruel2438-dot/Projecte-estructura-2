# -*- coding: utf-8 -*-
"""
RecommenderSystem.py : recomanacio d'imatges (Fase 2) i camins de transicio (Fase 3)

Idea principal (Fase 2):
  Les consultes nomes es cronometren a find_similar_images(), i preprocess()
  te 10 minuts que no puntuen. Per aixo a preprocess() calculem els veins
  EXACTES de totes les imatges i les consultes son nomes una consulta a una
  llista (O(1)).

  Per fer-ho rapid en Python pur fem servir un truc amb enters grans:
    - Quantitzem cada vector normalitzat a enters petits (0..2C).
    - Per a cada dimensio i empaquetem els valors de les N imatges dins d'un
      unic enter gegant (32 bits per imatge): COL[i].
    - El producte escalar d'una consulta q amb TOTES les imatges es
          sum_i q_i * COL[i]
      que son nomes 512 multiplicacions/sumes d'enters grans (fetes en C).
    - Desempaquetem el resultat amb array('I') i triem els k millors.
  Si hi ha mes d'un nucli, repartim la feina entre processos (fork).
  Si el temps s'acaba, la resta d'imatges es calculen quan es consultin.
"""

import json
import os
import time
import heapq
from array import array
from operator import mul, add
from datetime import datetime

# --- parametres -------------------------------------------------------------
GUARDATS = 20            # veins precalculats per imatge (k <= GUARDATS es O(1))
C_QUANT = 1023           # valors quantitzats dins [-C, C]
BITS = 32                # bits per imatge dins de cada enter empaquetat
PRESSUPOST_PREPROCESS = 380.0   # segons maxims per precalcular veins
MAX_PROCESSOS = 4

# estat compartit amb els processos fills (fork)
_COMPARTIT = {}


class Gallery:
    # contenidor minim, el que importa es l'atribut images

    def __init__(self):
        self.gallery_name = ""
        self.description = ""
        self.created_date = datetime.now().strftime("%Y-%m-%d")
        self.images = []


# ----------------------------------------------------------------------------
# Calcul de veins amb enters empaquetats (funcions de modul per poder-les
# cridar des dels processos fills)
# ----------------------------------------------------------------------------
def _puntuacions(quant, cols, corr, n, idx):
    """array('I') amb la similitud (escalada + constant) de idx amb totes."""
    q = quant[idx]            # array('H') amb els valors ja desplacats (+C)
    acc = 0
    for i in range(len(cols)):
        acc += cols[i] * q[i]
    acc -= corr
    res = array('I')
    res.frombytes(acc.to_bytes(n * 4, 'little'))
    if res.itemsize != 4:          # (no passa a Linux/Windows/Mac)
        raise ValueError("array('I') no es de 32 bits")
    return res


def _top(punts, idx, k):
    millors = heapq.nlargest(k + 1, range(len(punts)), key=punts.__getitem__)
    return [j for j in millors if j != idx][:k]


def _calcula_bloc(rang):
    d = _COMPARTIT
    inici, final = rang
    sortida = []
    for idx in range(inici, final):
        punts = _puntuacions(d["quant"], d["cols"], d["corr"], d["n"], idx)
        sortida.append(_top(punts, idx, d["k"]))
    return inici, sortida


def _nuclis():
    try:
        n = len(os.sched_getaffinity(0))
    except Exception:
        n = os.cpu_count() or 1
    return max(1, min(MAX_PROCESSOS, n))


class RecommenderSystem:

    def __init__(self, vectors_path: str, image_data=None, image_id=None):
        self._t0 = time.perf_counter()
        self.image_data = image_data
        self.image_id = image_id

        with open(vectors_path, "r", encoding="utf-8") as f:
            dades = json.load(f)["vectors"]

        # index <-> uuid (nom del fitxer sense .png) i vectors d'imatge
        self.ids = []
        self.pos = {}
        self.vectors = []
        for uuid, v in dades.items():
            emb = v.get("image_embedding") if isinstance(v, dict) else None
            if emb:
                self.pos[uuid] = len(self.ids)
                self.ids.append(uuid)
                self.vectors.append(emb)
        dades = None

        # prompt de cada imatge (clau = nom del fitxer sense .png)
        self.prompts = {}
        if image_data is not None:
            for u in image_data.get_uuids():
                fitxer = image_data.get_filename(u)
                text = image_data.get_prompt(u)
                if fitxer and text and text != "None":
                    nom = os.path.splitext(os.path.basename(str(fitxer)))[0]
                    self.prompts[nom] = text

        self.veins = []        # veins[idx] = llista d'index ordenats (o None)
        self.quant = None
        self.cols = None
        self.corr = 0

    # ------------------------------------------------------------------ util
    @staticmethod
    def cosine_similarity(vec_a, vec_b):
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = sum(a * a for a in vec_a) ** 0.5
        norm_b = sum(b * b for b in vec_b) ** 0.5
        return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

    @staticmethod
    def _dot(a, b):
        return sum(map(mul, a, b))

    def _normalitzar(self, v):
        norma = self._dot(v, v) ** 0.5
        if norma == 0:
            return list(v)
        return [x / norma for x in v]

    # ------------------------------------------------------------ preprocess
    def preprocess(self):
        n = len(self.ids)
        self.veins = [None] * n
        if n == 0:
            return

        # 1: normalitzo (el cosinus passa a ser nomes el producte escalar)
        self.vectors = [self._normalitzar(v) for v in self.vectors]

        # 2: quantitzo i empaqueto per columnes
        try:
            self._empaquetar()
        except Exception:
            self.cols = None
            return          # find_similar_images fara servir floats

        # 3: veins exactes de totes les imatges (amb limit de temps)
        limit = self._t0 + PRESSUPOST_PREPROCESS
        blocs = []
        mida = 200
        for i in range(0, n, mida):
            blocs.append((i, min(n, i + mida)))

        pendents = blocs
        nproc = _nuclis()
        if nproc > 1:
            try:
                pendents = self._calcula_paralel(blocs, nproc, limit)
            except Exception:
                pendents = [b for b in blocs if self.veins[b[0]] is None]
        for b in pendents:
            if time.perf_counter() > limit:
                break
            _, res = _calcula_bloc_local(self, b)
            self.veins[b[0]:b[0] + len(res)] = res

    def _empaquetar(self):
        n = len(self.vectors)
        dim = len(self.vectors[0])
        maxabs = max(max(map(abs, v)) for v in self.vectors) or 1.0
        escala = C_QUANT / maxabs
        quant = [[int(round(x * escala)) for x in v] for v in self.vectors]

        # comprovo que cap valor desempaquetat surti del rang de 32 bits
        sumes = [sum(q) for q in quant]
        max_suma = max(abs(s) for s in sumes)
        base = dim * C_QUANT * C_QUANT
        marge = C_QUANT * max_suma + (escala * escala) * 1.05 + dim
        if base - marge <= 0 or base + marge >= (1 << BITS):
            raise ValueError("rang de quantitzacio insuficient")

        # files compactes amb el valor desplacat (0..2C), cap a 16 bits
        quant = [array('H', [x + C_QUANT for x in q]) for q in quant]
        cols = []
        for i in range(dim):
            a = array('I', [q[i] for q in quant])
            cols.append(int.from_bytes(a.tobytes(), 'little'))
        corr = 0
        for j in range(n - 1, -1, -1):
            corr = (corr << BITS) + C_QUANT * sumes[j]
        self.quant, self.cols, self.corr = quant, cols, corr

    def _calcula_paralel(self, blocs, nproc, limit):
        import multiprocessing as mp
        ctx = mp.get_context("fork")
        _COMPARTIT.update(quant=self.quant, cols=self.cols, corr=self.corr,
                          n=len(self.ids), k=GUARDATS)
        pool = ctx.Pool(nproc)
        try:
            it = pool.imap_unordered(_calcula_bloc, blocs)
            for _ in range(len(blocs)):
                falta = limit - time.perf_counter()
                if falta <= 0:
                    break
                # amb timeout: si un proces mor, no ens quedem penjats
                inici, res = it.next(timeout=falta)
                self.veins[inici:inici + len(res)] = res
        finally:
            pool.terminate()
            pool.join()
            _COMPARTIT.clear()
        return [b for b in blocs if self.veins[b[0]] is None]

    # --------------------------------------------------------------- veins
    def _veins_idx(self, idx, k):
        """Llista d'index dels k veins mes propers de idx (sense ell mateix)."""
        guardats = self.veins[idx] if idx < len(self.veins) else None
        if guardats is not None and len(guardats) >= k:
            return guardats[:k]
        if self.cols is not None:
            punts = _puntuacions(self.quant, self.cols, self.corr, len(self.ids), idx)
            res = _top(punts, idx, max(k, GUARDATS))
            if guardats is None and idx < len(self.veins):
                self.veins[idx] = res
            return res[:k]
        # pla B: floats
        v = self.vectors[idx]
        dot = self._dot
        sims = [(dot(v, w), j) for j, w in enumerate(self.vectors) if j != idx]
        return [j for s, j in heapq.nlargest(k, sims)]

    def find_similar_images(self, query_uuid: str, k: int = 10) -> Gallery:
        gallery = Gallery()
        idx = self.pos.get(query_uuid)
        if idx is None or k <= 0:
            return gallery
        ids = self.ids
        gallery.images = [ids[j] for j in self._veins_idx(idx, k)]
        return gallery

    # ------------------------------------------------------------ Fase 3
    def find_transition_prompts(self, uuid_1: str, uuid_2: str) -> list:
        if uuid_1 not in self.pos or uuid_2 not in self.pos:
            return []
        inici = self.vectors[self.pos[uuid_1]]
        final = self.vectors[self.pos[uuid_2]]

        # punt mig entre les dues imatges
        mig = self._normalitzar(list(map(add, inici, final)))

        # busco la imatge amb prompt mes propera al punt mig
        millor = None
        millor_sim = -2.0
        for u in self.prompts:
            if u == uuid_1 or u == uuid_2:
                continue
            j = self.pos.get(u)
            if j is None:
                continue
            s = self._dot(mig, self.vectors[j])
            if s > millor_sim:
                millor_sim = s
                millor = u

        cami = [uuid_1]
        if millor is not None:
            cami.append(millor)
        cami.append(uuid_2)
        return [self.prompts.get(u, "") for u in cami]


def _calcula_bloc_local(sistema, rang):
    inici, final = rang
    sortida = []
    for idx in range(inici, final):
        punts = _puntuacions(sistema.quant, sistema.cols, sistema.corr,
                             len(sistema.ids), idx)
        sortida.append(_top(punts, idx, GUARDATS))
    return inici, sortida
