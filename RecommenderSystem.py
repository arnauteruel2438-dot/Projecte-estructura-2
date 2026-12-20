# -*- coding: utf-8 -*-
"""
RecommenderSystem.py : recomanacio d'imatges (Fase 2) i camins de transicio (Fase 3)

Tot el que es pot calcular es calcula a preprocess() (no compta per al temps):

Fase 2 - veins EXACTES de totes les imatges.
  Truc per fer-ho rapid en Python pur: quantitzem els vectors normalitzats a
  enters i, per a cada dimensio i, empaquetem els valors de les N imatges dins
  d'un unic enter gegant COL[i] (32 bits per imatge). Aleshores
        sum_i q_i * COL[i]
  dona d'un sol cop el producte escalar de q amb TOTES les imatges
  (512 operacions d'enters grans, fetes en C). Ho repartim entre nuclis.
  Una consulta es nomes llegir una llista -> O(1).

Fase 3 - el mateix graf que la versio anterior:
  nodes = imatges amb prompt, aresta si similitud > UMBRAL, pes = 1 - similitud,
  cami = Dijkstra bidireccional (si no hi ha cami, la imatge amb prompt mes
  propera al punt mig). Com que ja tenim totes les similituds de la Fase 2,
  les arestes surten gratis. A mes:
    - nodes i arestes amb enters (llistes en lloc de diccionaris),
    - components connexos precalculats: si no hi ha cami ho sabem en O(1),
    - punt mig rapid: guardem la similitud (empaquetada) de cada node amb tots
      els nodes; sumar-ne dues es una sola suma d'enters grans, i nomes cal
      comprovar en floats els pocs candidats que poden guanyar.
"""

import json
import os
import time
import heapq
from array import array
from operator import mul, add
from datetime import datetime

# --- parametres -------------------------------------------------------------
GUARDATS = 20            # veins precalculats per imatge
C_QUANT = 1023           # valors quantitzats dins [-C, C]
BITS = 32                # bits per imatge dins de cada enter empaquetat
UMBRAL = 0.7             # aresta del graf si la similitud es mes gran que aixo
MARGE_Q = 0.03           # marge inicial per l'error de quantitzacio (es recalcula)
TEMPS_VEINS = 400.0      # segons (des del constructor) per calcular veins/arestes
MAX_PROCESSOS = 4
INF = float("inf")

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
# Calcul amb enters empaquetats (funcions de modul per als processos fills)
# ----------------------------------------------------------------------------
def _puntuacions(quant, cols, corr, n, idx):
    """array('I'): similitud escalada (+ una constant) de idx amb totes."""
    q = quant[idx]            # array('H') amb els valors ja desplacats (+C)
    acc = 0
    for i in range(len(cols)):
        acc += cols[i] * q[i]
    acc -= corr
    res = array('I')
    res.frombytes(acc.to_bytes(n * 4, 'little'))
    return res


def _fila(d, idx):
    """(top-k veins de idx, candidats a aresta si idx es node del graf)."""
    punts = _puntuacions(d["quant"], d["cols"], d["corr"], d["n"], idx)
    millors = heapq.nlargest(d["k"] + 1, range(d["n"]), key=punts.__getitem__)
    top = [j for j in millors if j != idx][:d["k"]]
    cands = None
    fila_nodes = None
    if d["es_node"][idx]:
        llindar = d["llindar"][idx]
        es_node = d["es_node"]
        cands = [j for j in range(idx + 1, d["n"])
                 if punts[j] > llindar and es_node[j]]
        if d["guarda_files"]:
            # similitud (escalada) amb tots els nodes, per al punt mig
            fila_nodes = array('I', map(punts.__getitem__, d["nodes"])).tobytes()
    return top, cands, fila_nodes


def _calcula_bloc(rang):
    d = _COMPARTIT
    inici, final = rang
    return inici, [_fila(d, idx) for idx in range(inici, final)]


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

        n = len(self.ids)
        self.veins = [None] * n          # Fase 2: veins[idx] = llista d'index
        self.quant = None
        self.cols = None
        self.corr = 0
        self.sumes = None
        self.escala = 1.0
        self.marge_q = MARGE_Q

        # Fase 3: nodes = imatges amb prompt (mateix ordre que abans)
        self.nodes = [self.pos[u] for u in self.prompts if u in self.pos]
        self.node_de = {}                # index d'imatge -> index de node
        for k, idx in enumerate(self.nodes):
            self.node_de[idx] = k
        self.adj = None                  # adj[node] = [(vei, pes), ...]
        self.graf_complet = False
        self.component = None            # component connex de cada node
        self.files = [None] * len(self.nodes)   # similituds empaquetades
        self.files_ok = False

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
        if n == 0:
            return

        # 1: normalitzo (el cosinus passa a ser nomes el producte escalar)
        self.vectors = [self._normalitzar(v) for v in self.vectors]

        # 2: quantitzo i empaqueto per columnes
        try:
            self._empaquetar()
        except Exception:
            self.cols = None

        # 3: veins exactes + candidats a aresta de totes les imatges
        candidats = [None] * n
        if self.cols is not None:
            self._calcula_files(candidats)

        # 4: graf de la Fase 3 (arestes amb la similitud exacta en floats)
        self._crear_graf(candidats)
        candidats = None

        # 5: components connexos (per saber al moment si hi ha cami)
        if self.graf_complet:
            self._components()

    def _components(self):
        # si dos nodes son a components diferents no hi ha cami: ens estalviem
        # el Dijkstra (que recorreria tot el component) i anem al punt mig
        adj = self.adj
        comp = [-1] * len(adj)
        c = 0
        for s in range(len(adj)):
            if comp[s] >= 0:
                continue
            comp[s] = c
            pila = [s]
            while pila:
                u = pila.pop()
                for v, _ in adj[u]:
                    if comp[v] < 0:
                        comp[v] = c
                        pila.append(v)
            c += 1
        self.component = comp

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

        quant = [array('H', [x + C_QUANT for x in q]) for q in quant]
        cols = []
        for i in range(dim):
            a = array('I', [q[i] for q in quant])
            cols.append(int.from_bytes(a.tobytes(), 'little'))
        corr = 0
        for j in range(n - 1, -1, -1):
            corr = (corr << BITS) + C_QUANT * sumes[j]
        self.quant, self.cols, self.corr = quant, cols, corr
        self.sumes, self.escala = sumes, escala
        # cota de l'error de quantitzacio en un cosinus (cada component
        # s'arrodoneix com a molt 0.5):  |err| <= 0.5*(|a|_1 + |b|_1)/escala
        max_l1 = max(sum(map(abs, v)) for v in self.vectors)
        self.marge_q = 1.01 * max_l1 / escala + 1e-9

    def _dades_files(self):
        n = len(self.ids)
        dim = len(self.cols)
        es_node = bytearray(n)
        for idx in self.nodes:
            es_node[idx] = 1
        # valor desempaquetat = escala^2 * cos + C*suma(q) + dim*C^2
        base = dim * C_QUANT * C_QUANT
        e2 = self.escala * self.escala
        llindar = [base + C_QUANT * self.sumes[i] + e2 * (UMBRAL - self.marge_q)
                   for i in range(n)]
        # dues files sumades han de cabre en 32 bits
        maxim = base + C_QUANT * max(abs(x) for x in self.sumes) + e2 * 1.05 + dim
        self.files_ok = 2 * maxim < (1 << BITS)
        return {"quant": self.quant, "cols": self.cols, "corr": self.corr,
                "n": n, "k": GUARDATS, "es_node": es_node, "llindar": llindar,
                "nodes": self.nodes, "guarda_files": self.files_ok}

    def _calcula_files(self, candidats):
        n = len(self.ids)
        limit = self._t0 + TEMPS_VEINS
        blocs = [(i, min(n, i + 100)) for i in range(0, n, 100)]
        _COMPARTIT.clear()
        _COMPARTIT.update(self._dades_files())
        try:
            nproc = _nuclis()
            if nproc > 1:
                try:
                    self._calcula_paralel(blocs, nproc, limit, candidats)
                except Exception:
                    pass
            for b in blocs:
                if self.veins[b[0]] is not None:
                    continue
                if time.perf_counter() > limit:
                    break
                self._guarda(_calcula_bloc(b), candidats)
        finally:
            _COMPARTIT.clear()

    def _guarda(self, resultat, candidats):
        inici, files = resultat
        for d, (top, cands, fila) in enumerate(files):
            idx = inici + d
            self.veins[idx] = top
            candidats[idx] = cands
            if fila is not None:
                self.files[self.node_de[idx]] = int.from_bytes(fila, 'little')

    def _calcula_paralel(self, blocs, nproc, limit, candidats):
        import multiprocessing as mp
        ctx = mp.get_context("fork")
        pool = ctx.Pool(nproc)
        try:
            it = pool.imap_unordered(_calcula_bloc, blocs)
            for _ in range(len(blocs)):
                falta = limit - time.perf_counter()
                if falta <= 0:
                    break
                # amb timeout: si un proces mor, no ens quedem penjats
                self._guarda(it.next(timeout=falta), candidats)
        finally:
            pool.terminate()
            pool.join()

    # ----------------------------------------------------------- graf (F3)
    def _crear_graf(self, candidats):
        nn = len(self.nodes)
        adj = [[] for _ in range(nn)]
        node_de = self.node_de
        vecs = self.vectors
        dot = self._dot
        limit = self._t0 + TEMPS_VEINS + 60.0
        for a in range(nn):
            ia = self.nodes[a]
            cands = candidats[ia]
            va = vecs[ia]
            if cands is None:
                # fila no calculada: la faig en floats (com abans)
                if time.perf_counter() > limit:
                    return              # graf incomplet -> punt mig
                cands = [ib for ib in self.nodes if ib > ia]
            for ib in cands:
                s = dot(va, vecs[ib])
                if s > UMBRAL:
                    # max per si s surt 1.0000001 (imatges repetides)
                    pes = max(0.0, 1 - s)
                    b = node_de[ib]
                    adj[a].append((b, pes))
                    adj[b].append((a, pes))
        # mateix ordre de veins que la versio amb diccionaris
        for llista in adj:
            llista.sort()
        self.adj = adj
        self.graf_complet = True

    # --------------------------------------------------------------- Fase 2
    def _veins_idx(self, idx, k):
        guardats = self.veins[idx]
        if guardats is not None and len(guardats) >= k:
            return guardats[:k]
        if self.cols is not None:
            punts = _puntuacions(self.quant, self.cols, self.corr, len(self.ids), idx)
            millors = heapq.nlargest(max(k, GUARDATS) + 1, range(len(punts)),
                                     key=punts.__getitem__)
            res = [j for j in millors if j != idx]
            if guardats is None:
                self.veins[idx] = res[:GUARDATS]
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

    # --------------------------------------------------------------- Fase 3
    def find_transition_prompts(self, uuid_1: str, uuid_2: str) -> list:
        if uuid_1 not in self.pos or uuid_2 not in self.pos:
            return []

        cami = None
        a = self.node_de.get(self.pos[uuid_1])
        b = self.node_de.get(self.pos[uuid_2])
        if (self.graf_complet and a is not None and b is not None
                and (self.component is None
                     or self.component[a] == self.component[b])):
            cami_nodes = self._dijkstra_doble(a, b)
            if cami_nodes is not None:
                ids = self.ids
                nodes = self.nodes
                cami = [ids[nodes[x]] for x in cami_nodes]

        # si no hi ha cami pel graf, faig servir el punt mig
        if cami is None:
            cami = self._cami_punt_mig(uuid_1, uuid_2)

        return [self.prompts.get(u, "") for u in cami]

    def _dijkstra_doble(self, inici, final):
        # dijkstra des dels dos extrems a la vegada (el graf no te direccio)
        # para quan les dues cerques ja no poden millorar el millor cami trobat
        if inici == final:
            return [inici]
        adj = self.adj
        dist = ({inici: 0.0}, {final: 0.0})
        anterior = ({}, {})
        cues = ([(0.0, inici)], [(0.0, final)])
        fets = (set(), set())
        millor = INF
        trobada = None
        pop = heapq.heappop
        push = heapq.heappush

        while cues[0] and cues[1]:
            if cues[0][0][0] + cues[1][0][0] >= millor:
                break
            # avanço per la cua que te la distancia mes petita
            c = 0 if cues[0][0][0] <= cues[1][0][0] else 1
            d, u = pop(cues[c])
            fc = fets[c]
            if u in fc:
                continue
            fc.add(u)
            dc = dist[c]
            ac = anterior[c]
            cc = cues[c]
            altra = dist[1 - c]
            for v, pes in adj[u]:
                nova = d + pes
                if nova < dc.get(v, INF):
                    dc[v] = nova
                    ac[v] = u
                    push(cc, (nova, v))
                # si l'altra cerca ja ha arribat a v, tinc un cami
                dv = altra.get(v)
                if dv is not None and nova + dv < millor:
                    millor = nova + dv
                    trobada = v

        if trobada is None:
            return None

        # tros des de l'inici fins al punt de trobada
        cami = [trobada]
        while cami[-1] != inici:
            cami.append(anterior[0][cami[-1]])
        cami.reverse()
        # tros des del punt de trobada fins al final
        x = trobada
        while x != final:
            x = anterior[1][x]
            cami.append(x)
        return cami

    def _fila_node(self, idx):
        """Similituds escalades de la imatge idx amb tots els nodes (enter)."""
        k = self.node_de.get(idx)
        if k is not None and self.files[k] is not None:
            return self.files[k]
        punts = _puntuacions(self.quant, self.cols, self.corr, len(self.ids), idx)
        return int.from_bytes(
            array('I', map(punts.__getitem__, self.nodes)).tobytes(), 'little')

    def _candidats_mig(self, i1, i2):
        """Nodes que poden ser el mes proper al punt mig (o None si no se sap)."""
        if self.cols is None or not self.files_ok or not self.nodes:
            return None
        suma = self._fila_node(i1) + self._fila_node(i2)
        vals = array('I')
        vals.frombytes(suma.to_bytes(len(self.nodes) * 4, 'little'))
        excl = (self.node_de.get(i1), self.node_de.get(i2))
        ordre = heapq.nlargest(40, range(len(vals)), key=vals.__getitem__)
        ordre = [k for k in ordre if k not in excl]
        if not ordre:
            return None
        # error maxim: cada suma pot errar 2*marge, i comparem dues sumes
        marge = 4 * self.escala * self.escala * self.marge_q
        llindar = vals[ordre[0]] - marge
        if vals[ordre[-1]] >= llindar:
            # massa empats a prop del maxim: millor recorrer-ho tot
            return None
        return sorted(k for k in ordre if vals[k] >= llindar)

    def _cami_punt_mig(self, uuid_1, uuid_2):
        i1, i2 = self.pos[uuid_1], self.pos[uuid_2]
        inici = self.vectors[i1]
        final = self.vectors[i2]
        mig = self._normalitzar(list(map(add, inici, final)))

        # nomes cal mirar els pocs nodes que poden guanyar (en l'ordre original)
        candidats = None
        try:
            candidats = self._candidats_mig(i1, i2)
        except Exception:
            candidats = None
        if candidats is not None:
            ids, nodes = self.ids, self.nodes
            llista = [ids[nodes[k]] for k in candidats]
        else:
            llista = self.prompts

        # imatge amb prompt mes propera al punt mig
        millor = None
        millor_sim = -2.0
        for u in llista:
            if u == uuid_1 or u == uuid_2 or u not in self.pos:
                continue
            s = self._dot(mig, self.vectors[self.pos[u]])
            if s > millor_sim:
                millor_sim = s
                millor = u

        cami = [uuid_1]
        if millor is not None:
            cami.append(millor)
        cami.append(uuid_2)
        return cami
