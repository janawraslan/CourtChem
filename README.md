# CourtChem
See what kind of game a five-man lineup leans toward: turnovers, three-point shots and rim attacks.

**Live:** add your GitHub Pages link here

## How it works
- A coach sets score, minutes, defense and who is unavailable, then drags players onto the court.
- Each lineup's style estimate comes from how its ten pairs played (shrunk toward the team average).
- A lineup is rated lower or higher when that estimate is in the bottom or top 20% of tested lineups.

## Tested results (30 teams, 2023-24 to 2025-26, 1,494 later five-man lineups)
| Rating | Held up | Any lineup |
|---|---|---|
| More threes | 73% | 50% |
| Fewer threes | 69% | 50% |
| Fewer turnovers | 69% | 60% |
| Fewer rim attacks | 63% | 53% |
| More rim attacks | 57% | 47% |
| More turnovers | 47% | 40% (not reliable) |

## Run it
    pip install -r requirements.txt
    python validate.py        # downloads three seasons, writes validation.json
    python export_data.py     # builds data.json
    python -m http.server     # open http://localhost:8000

## Limits
It does not predict winners: pair chemistry's correlation with later net rating is only about 0.10. The Fit score and defense presets are untested. Free throws are excluded. Court positions are typed in by hand.

## Credits
Play-by-play from [shufinskiy/nba_data](https://github.com/shufinskiy/nba_data). Headshots load from the NBA CDN. Not affiliated with the NBA. Built with help from an AI assistant (Claude).
