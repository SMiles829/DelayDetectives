# DelayDetectives

Predicting whether a flight arrives at least 15 minutes late.

- **Version1/**: archived 2024 code, tests, results, and project progress.
- **Version2/**: active comparisons using only `Data/2025/processed`, split January-August / September-October / November-December. See [workflow instructions](Version2/README.txt).
- **Data/2024/raw/** and **Data/2024/processed/**: original 2024 datasets.
- **Data/2025/raw/**: new 2025 exports; optional processed samples go in **Data/2025/processed/**.
- **.venv/**: shared Python environment.

Run Version2 from the repository root:

```powershell
.venv/Scripts/python.exe Version2/restart_flight_delay.py
```

Run Version1 checks:

```powershell
cd Version1
../.venv/Scripts/python.exe -m unittest discover -s tests -v
```
