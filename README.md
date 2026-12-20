# Projecte-estructura-2

Pràctica d'Estructura de Dades — **segon lliurament** (sistema de recomanació d'imatges amb vectors CLIP).

## Fitxers obligatoris (a l'arrel)
- `RecommenderSystem.py` — classe `RecommenderSystem(vectors_path, image_data, image_id)` amb `preprocess()`, `find_similar_images(uuid, k=10)` i `find_transition_prompts(uuid1, uuid2)` *(pendent: partir de la plantilla oficial)*
- `ImageFiles.py`, `ImageID.py`, `ImageData.py`, `SearchMetadata.py` — del primer lliurament (a optimitzar, sobretot `SearchMetadata`)

## Altres fitxers del primer lliurament
- `Gallery.py`, `ImageViewer.py`, `p1_main.py`

## Restriccions
- Només llibreria estàndard de Python + Pillow (res de numpy, pandas, scipy...).
- No pujar `cfg.py`, les imatges ni `clip_vectors_2026.json` (ignorats a `.gitignore`).
- Sense `input()` ni mostrar imatges.

## Avaluació
| Fase | Què | Punts |
|---|---|---|
| 1 | `SearchMetadata` (95 cerques, correcció + velocitat, límit 20 s) | 20 |
| 2 | `find_similar_images` (1.000 consultes, recall@100 + velocitat, límit 120 s) | 40 |
| 3 | `find_transition_prompts` (3 consultes, qualitat + temps, límit 300 s) | 40 |
