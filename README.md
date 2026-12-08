# ambugreen
AmbuGreen : feu vert prioritaire pour les ambulances par TinyML (Raspberry Pi 4 + Arduino Uno)

## Layout

| Path | What |
|---|---|
| `docs/` | vision model design and the implementation plan |
| `config/ambugreen.yaml` | every threshold and timing (decision, Uno, Pi, model, simulation) |
| `src/ambugreen/` | `decision.py` (Pi confirm/release), `protocol.py` (serial line), `uno.py` (light state machine), `classifier.py` (int8 TFLite scorer), `simulation.py` (2-lane Pygame), `curate.py` (dataset) |
| `data/` | re-labelled toy maquette dataset, see `data/README.md` |
| `notebooks/ambugreen_mobilenet_simulation.ipynb` | train MobileNetV2, export int8, evaluate, run the simulation |
| `models/` | the exported int8 model |
| `simulation/` | earlier 4-way ResNet-18 simulation (kept as is) |

## Run

```powershell
uv sync
uv run pytest -q
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/ambugreen_mobilenet_simulation.ipynb
```

For the interactive simulation, open the notebook and set `RUN_INTERACTIVE = True` in section 10.
Keys: `A` / `B` send an ambulance, `K` stops the Pi heartbeat, `L` loses lane A's stream, `SPACE` pause, `ESC` quit.
