# TQ-Messung an echten Schichten

Vergleicht TQ2_T, TQK6 und TQK7 mit IQ2, Q2_K, IQ3 und ternären Formaten. Gelesen werden nur einzelne Experten, nicht das ganze Modell.

## Starten

1. Beide Ordner (`.github/workflows` und `tq-bench`) in den Standard-Branch des Repos legen.
2. Unter Actions „TQ layer benchmark“ wählen und „Run workflow“ drücken.
3. Das Ergebnis steht als Tabelle in der Zusammenfassung des Laufs.

Der Workflow braucht keine Secrets und lädt nichts zu Hugging Face hoch.

## Grenzen

- Die imatrix stammt vom Basismodell Qwen4-35B-A3B (Unsloth), nicht von Agent-Venus.
- Der Fehler ersetzt keine KL-Messung am ganzen Modell.
- Die ternären Zeilen sind direkte Näherungen, nicht das fertige Modell von TernaryNet.

Format und Codebuch: agentionai/llama.cpp (MIT). Encoder: eigenständig geschrieben.
