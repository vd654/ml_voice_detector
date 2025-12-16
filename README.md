## Real vs. Synthetic Voice Detection (Open-Source, Local-First)

Dieses Projekt stellt ein **lokales, reproduzierbares ML-System** bereit, um **reale menschliche Sprache** von **synthetisch/AI-generierter Sprache (Deepfakes)** zu unterscheiden.

- **Ziel**: Binärer Klassifikator, Labelkonvention: `0 = real`, `1 = synthetic`
- **Interface**:
  - **CLI**: `train.py`, `evaluate.py`, `predict.py`
  - **Optional**: Lokale Web-Demo via `app.py` (FastAPI)
- **Technologie**: Python 3.10+, PyTorch, torchaudio, TensorBoard

Die Implementierung ist bewusst modular gehalten (`src/data`, `src/features`, `src/models`, `src/train`, `src/eval`, `src/inference`, `src/utils`), um Erweiterungen (z.B. neue Datensätze, andere Modelle) zu erleichtern.

---

## 1. Setup

### 1.1. Python-Umgebung

Empfohlen: virtuelle Umgebung verwenden.

```bash
cd ml_voice_detector
python3 -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 1.2. Projektstruktur (Übersicht)

```text
ml_voice_detector/
  requirements.txt
  README.md
  configs/
    base.yaml
  src/
    data/
    features/
    models/
    train/
    eval/
    inference/
    utils/
  train.py
  evaluate.py
  predict.py
  app.py           # optionale Web-Demo (FastAPI)
```

---

## 2. Offene Datensätze (nur Open-Source)

Dieses Projekt sieht **Dataset-Adapter** für mindestens zwei offene Corpora vor, z.B.:

- **ASVspoof 2019 LA** (Logical Access): reale vs. synthetische Stimmen
  - Webseite: siehe offizielle ASVspoof-Homepage
  - Typische Struktur: getrennte Splits (train, dev, eval) und Protokolldateien mit Meta-Informationen
- **WaveFake** oder **Fake-or-Real (FoR)**:
  - Sammlung von realen und synthetischen Sprachbeispielen aus verschiedenen TTS/VC-Systemen.

Die Adapter werden als reine Python-Module unter `src/data/` implementiert und **erwarten lokale Pfade**, in die du die Datensätze herunterlädst/entpackst.

### 2.1. Download / Vorbereitung (Beispielskizze)

1. Lade die gewünschten Datensätze von deren offiziellen Seiten herunter.
2. Entpacke sie in ein Verzeichnis deiner Wahl, z.B.:

   ```text
   /data/asvspoof2019_LA/
   /data/wavefake/
   ```

3. Passe die Pfade in der Konfiguration `configs/base.yaml` an (siehe Abschnitt „Konfiguration“).

Die Dataset-Adapter kapseln:

- **Parsing** der Metadaten/Protokolle
- **Label-Zuordnung** (`0 = real`, `1 = synthetic`)
- Optional: **Speaker-Informationen** für Leakage-Schutz (kein Sprecher-Overlap zwischen Train/Val/Test, falls möglich)

---

## 3. Konfiguration

Kernkonfiguration in `configs/base.yaml` (kann via CLI-Argument überschrieben werden):

- **Allgemein**:
  - `seed`: fixer Zufallssamen für Reproduzierbarkeit
  - `output_dir`: Ausgabeverzeichnis (Checkpoints, Logs)
- **Daten**:
  - `sample_rate`: Ziel-Abtastrate (z.B. 16 kHz)
  - `duration_seconds`: feste Segmentlänge (Trim/Pad)
  - `datasets`: Liste aktivierter Datensätze mit Pfaden und Gewichten
- **Features**:
  - `n_mels`, `n_fft`, `hop_length`, `use_mfcc` (optional)
- **Modell**:
  - Architektur: `cnn_crnn` (Baseline), später austauschbar (z.B. Lightweight-Transformer)
- **Training**:
  - `batch_size`, `num_epochs`, `learning_rate`, `optimizer`, `scheduler`
  - `mixed_precision`: `true/false` (AMP)
- **Evaluation**:
  - Speichere Metriken (Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix)

Du kannst deine eigene YAML-Datei anlegen und über `--config` an `train.py` / `evaluate.py` übergeben.

---

## 4. Training (CLI)

```bash
cd ml_voice_detector
python train.py --config configs/base.yaml
```

Wichtige Optionen (über CLI-Argumente übersteuerbar, Details siehst du in `train.py`):

- `--config`: Pfad zur YAML-Konfiguration
- `--output-dir`: Ausgabeverzeichnis überschreiben
- `--num-epochs`, `--batch-size`, `--lr` etc.

Während des Trainings werden:

- **TensorBoard-Logs** unter `runs/…` geschrieben
- **Model-Checkpoints** im konfigurierten Ausgabepfad gespeichert

TensorBoard starten:

```bash
tensorboard --logdir runs
```

---

## 5. Evaluation (CLI)

Nach dem Training kannst du ein gespeichertes Modell auf Validierungs- oder Test-Splits evaluieren:

```bash
python evaluate.py \
  --config configs/base.yaml \
  --checkpoint path/to/checkpoint.pt
```

Ausgaben:

- **Gesamtmetriken**: Accuracy, Precision, Recall, F1, ROC-AUC
- **Konfusionsmatrix**
- **Optional**: per-Dataset-Breakdown (z.B. ASVspoof vs. WaveFake)

---

## 6. Inferenz (CLI: Einzeldatei)

Für die Klassifikation einer einzelnen Audiodatei (`.wav`, `.flac`, …):

```bash
python predict.py \
  --checkpoint path/to/checkpoint.pt \
  --audio path/to/file.wav \
  --config configs/base.yaml
```

Die Ausgabe enthält:

- **Wahrscheinlichkeit** für Klasse „synthetic“ (Score \\( p \\in [0, 1] \\))
- **Label**: `0` (real) oder `1` (synthetic)

---

## 7. Optionale Web-Demo (FastAPI)

Die Datei `app.py` stellt eine einfache **FastAPI**-Anwendung bereit, die:

- ein vortrainiertes Modell lädt
- einen Upload-Endpunkt `/predict` anbietet
- eine einfache HTML-Seite bereitstellt, auf der du eine Audiodatei auswählen und hochladen kannst

Beispiel:

```bash
uvicorn app:app --reload
```

Dann im Browser `http://localhost:8000` öffnen.

---

## 8. Reproduzierbarkeit und Engineering-Entscheidungen

- **Reproduzierbarkeit**:
  - Fester Seed für `random`, `numpy`, `torch`
  - Nach Möglichkeit deterministische Operatoren (`torch.use_deterministic_algorithms`), sofern Hardware/Backend dies zulässt
  - Kontrollierte DataLoader-Initialisierung (`worker_init_fn`, Generatoren)
- **Feature-Wahl**:
  - **Log-Mel-Spektrogramme** als robuster Standard für Sprach-/Audio-Modelle
  - Optionale **MFCCs** zur Kombination oder zum Vergleich
- **Modellwahl (Baseline)**:
  - Kompakte **CNN/CRNN-Architektur**:
    - CNN für lokale Zeit-Frequenz-Muster
    - RNN (z.B. GRU) für zeitliche Aggregation
  - Später austauschbar durch leichtgewichtige Transformer-Variante via Konfiguration
- **Metriken**:
  - Neben Accuracy sind **Precision, Recall, F1, ROC-AUC** wichtig, da Klassen oft **unausgeglichen** sind und False Positives/Negatives unterschiedliche Kosten haben.
  - Konfusionsmatrix hilft beim Interpretieren des Fehlverhaltens.

---

## 9. Limitierungen

- Das Modell ist **keine Produktionssicherheitslösung** gegen alle denkbaren Deepfakes, sondern ein **Forschungs-/Prototyp-System**.
- Generalisierung auf **neue Syntheseverfahren** oder stark verrauschte/komprimierte Aufnahmen kann eingeschränkt sein.
- Die Qualität hängt stark von:
  - der **Abdeckung der Datensätze** (verschiedene Sprecher, Sprachen, Synthesesysteme),
  - der **Sorgfalt bei Splits** (Speaker-Leakage vermeiden),
  - und den **Hyperparametern** ab.

---

## 10. Nächste Schritte / Erweiterungen

- Weitere Datensätze integrieren (z.B. zusätzliche Deepfake-Corpora).
- Lightweight-Transformer-Encoder als alternative Architektur ergänzen.
- Domain-Adaption / Multi-Task-Learning, um Robustheit zu erhöhen.
- Bessere Erkennung von OOD-Samples (z.B. Unsicherheits-/Kalibrationsmethoden).


