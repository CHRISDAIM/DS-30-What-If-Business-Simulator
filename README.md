# Interactive What-If Business Simulator

Compare staffing capacity and cost assumptions under learned bicycle demand.

**Evidence:** [UCI Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset). The raw data and fitted artifacts are not in version control. The pipeline downloads the named snapshots, prints a report and creates `docs/index.html` and `docs/results.json`. An existing archive with the same filename can be passed via `--data-dir`.

```bash
python -m venv .venv
# Activate the environment first (.venv/bin/activate or Windows Scripts/activate).
pip install -r requirements.txt
python main.py
python -m unittest -v
```

## Decision and limits

Illustrative queue-free capacity proxy, not a causal estimate. Historic hires are fulfilled demand and may omit unmet demand.

See [method notes](METHOD.md) and the [analysis report](docs/results.json). To view the interface offline, open `docs/index.html` in a browser.
