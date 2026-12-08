# Maquette dataset

`maquette/{ambulance,normal}/` is built from `labels.csv` by:

```bash
uv run python -m ambugreen.curate <smart-traffic-light export> data/labels.csv data/maquette
```

## Source and licence

"Smart Traffic light" by Traffic Classification, Roboflow Universe, version 6
(https://universe.roboflow.com/traffic-classification/smart-traffic-light-oijsf), licensed CC BY 4.0.
The images were re-labelled and cropped; the original folder classes are not used as labels.

## How the labels were made

Every image was reviewed by eye on contact sheets.

| Export images | What they show | Kept as |
|---|---|---|
| 261 numbered 2-lane photos (Ambulance, images) | a toy ambulance in one lane, toy traffic in both | left/right lane halves: the ambulance half `ambulance`, the other half `normal`; 31 photos where the ambulance straddles the split are dropped |
| Cars (389) | single toy-car close-ups | `normal` |
| Emergency (66) | toy ambulances, fire trucks, police cars | toy ambulance `ambulance` (25), other `normal` (30); montages, rescue squads, a real bus and an Ecto-1 dropped (11) |
| `WIN_*` photos (500) | a different multi-lane maquette with tiny ambulance-like vans that cannot be told apart reliably | dropped |
| Motor, Non-Cars, `==============================` | motorbikes, real roads, catalogue montages | dropped |

Result: 255 `ambulance`, 649 `normal`. Halves of one photo, and the many near-identical
consecutive photos, must stay in the same train/validation/test split (the notebook groups by photo).

## Limits

- Only one toy ambulance model appears in the 2-lane photos: the model can learn that van rather than
  "an ambulance". Photos of our own maquette and other toy ambulances are still needed.
- Halves are cut at the image centre, not at the painted lane line, so a crop can show a sliver of the other lane.
