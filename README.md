# CourtChem
Which Warriors five-man combination creates the dynamic a game moment needs, and what does it trade away? (2025-26 regular season)

- `events.csv`: shots and turnovers with lineups, built by the notebook from [shufinskiy/nba_data](https://github.com/shufinskiy/nba_data)
- `export_data.py`: chemistry, validation and substitution checks, written to `data.json`
- `index.html`: the whole interface (no build step)

Run: `pip install pandas numpy && python export_data.py && python -m http.server`

## Limits
Pair chemistry did not predict later five-man net rating (r is about -0.19). Samples are small, free throws are excluded, and defense-to-skill links are coaching rules of thumb. The co-pilot's local mode is rule-based.
