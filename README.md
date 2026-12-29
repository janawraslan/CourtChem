# CourtChem
Which Warriors five-man combination creates the dynamic a game moment needs, and what does it trade away? (2025-26 regular season)

- `events.csv`: shots and turnovers with lineups, built by the notebook from [shufinskiy/nba_data](https://github.com/shufinskiy/nba_data)
- `export_data.py`: chemistry, validation and substitution checks, written to `data.json`
- `index.html`: the whole interface (no build step)

Run: `pip install pandas numpy && python export_data.py && python -m http.server`

## Testing
`python validate.py` downloads three seasons and writes `validation.json`; then run `python export_data.py`.

## Limits
Across 90 team-seasons, pair chemistry has a small signal for later lineup net rating (r about 0.10), better than picking top scorers but not clearly better than individual ratings. It cannot predict games. Free throws are excluded, and defense-to-skill links are coaching rules of thumb.
