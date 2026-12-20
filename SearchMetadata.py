# -*- coding: utf-8 -*-
"""
SearchMetadata.py : cerques per metadades (Func6)
"""


class SearchMetadata:

    def __init__(self, image_data):
        self.data = image_data
        # llista (uuid, prompt), nomes es fa si cal
        self.prompts = None
        self.mida = -1

    def _crear_index(self):
        self.prompts = []
        for uuid in self.data.get_uuids():
            text = self.data.get_prompt(uuid)
            if text is not None:
                self.prompts.append((uuid, str(text)))
        self.mida = len(self.data)

    def _cerca(self, getter, sub: str) -> list:
        resultat = []
        if sub is None:
            return resultat
        sub = str(sub)
        for uuid in self.data.get_uuids():
            valor = getter(uuid)
            if valor is not None and str(valor).find(sub) != -1:
                resultat.append(uuid)
        return resultat

    def prompt(self, sub: str) -> list:
        if sub is None:
            return []
        sub = str(sub)

        # cas rapid: subcadena sense espais dins del rang indexat -> O(1)
        index = getattr(self.data, "subcadenes", None)
        if index is not None and self._indexable(sub):
            conjunt = index.get(sub)
            return list(conjunt) if conjunt else []

        # si no, recorro tots els prompts
        if self.prompts is None or self.mida != len(self.data):
            self._crear_index()
        return [uuid for uuid, text in self.prompts if sub in text]

    def _indexable(self, sub):
        # ha de cabre dins d'una sola paraula (cap espai de cap mena)
        mn = getattr(self.data, "min_sub", 3)
        mx = getattr(self.data, "max_sub", 0)
        if not (mn <= len(sub) <= mx):
            return False
        trossos = sub.split()
        return len(trossos) == 1 and trossos[0] == sub

    def model(self, sub: str) -> list:
        return self._cerca(self.data.get_model, sub)

    def seed(self, sub: str) -> list:
        return self._cerca(self.data.get_seed, sub)

    def cfg_scale(self, sub: str) -> list:
        return self._cerca(self.data.get_cfg_scale, sub)

    def steps(self, sub: str) -> list:
        return self._cerca(self.data.get_steps, sub)

    def sampler(self, sub: str) -> list:
        return self._cerca(self.data.get_sampler, sub)

    def date(self, sub: str) -> list:
        return self._cerca(self.data.get_created_date, sub)

    def generated(self, sub: str) -> list:
        return self._cerca(self.data.get_generated, sub)

    def dimensions(self, width: int, height: int) -> list:
        resultat = []
        try:
            buscat = (int(width), int(height))
        except (TypeError, ValueError):
            return resultat
        for uuid in self.data.get_uuids():
            if self.data.get_dimensions(uuid) == buscat:
                resultat.append(uuid)
        return resultat

    def and_operator(self, list1: list, list2: list) -> list:
        # els que son a les dues llistes
        list1 = list1 or []
        segona = set(list2 or [])
        resultat = []
        for uuid in list1:
            if uuid in segona and uuid not in resultat:
                resultat.append(uuid)
        return resultat

    def or_operator(self, list1: list, list2: list) -> list:
        # els d'alguna de les dues, sense repetir
        resultat = []
        for uuid in (list1 or []) + (list2 or []):
            if uuid not in resultat:
                resultat.append(uuid)
        return resultat

    def __str__(self):
        return f"SearchMetadata ({len(self.data)} imatges)"
