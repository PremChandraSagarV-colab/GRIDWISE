# GridWise — Experimental Learning Project

GridWise demonstrates energy analytics in three clearly separated modes:

1. **Measured state-grid context.** The app retrieves Karnataka's 15-minute demand ledger from India Energy Atlas, which labels each block by measured/estimated status and upstream source. GridWise displays measured blocks only, labels units and time, and refreshes every minute. This is state-grid demand in MW, not an individual building meter. A separate National Power Portal panel shows all-India demand and generation with its source timestamp and warns when its feed is delayed.
2. **Historical measured campus data drives the simulator by default.** The repository includes a 1,440-row, one-day sample from I-BLEND's Academic building meter, recorded on 10 August 2013 at one-minute intervals. The simulator replays this real meter trace and derives a rolling reference from preceding readings. Optional fault offsets are synthetic what-if overlays. Users can also upload one building CSV from I-BLEND. The full 52-month dataset covers seven IIIT-Delhi campus buildings and is not bundled here.
3. **Synthetic campus scenario.** The included campus series and fault injection are generated demonstrations. They are not RVCE telemetry, verified faults, savings, or model-accuracy results. The simulator sends no equipment or BMS commands.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

To rerun the older LSTM training workflow as well, install its additional packages with `python -m pip install -r requirements-training.txt`.

## Data sources

- National Power Portal, Real Time Data dashboard: <https://npp.gov.in/dashBoard/gc-map-dashboard-meritchart>
- India Energy Atlas, public Karnataka 15-minute demand ledger: <https://api.energymap.in/api/v1/states/karnataka/demand-15min?hours=24>
- India Energy Atlas grid endpoint documentation and labels: <https://www.energymap.in/developer/endpoints/grid>
- I-BLEND dataset record (CC0): <https://doi.org/10.6084/m9.figshare.6007637.v1>
- Rashid, Singh and Singh, “I-BLEND, a campus-scale commercial and residential buildings electrical energy dataset,” *Scientific Data* 6, 190015 (2019): <https://doi.org/10.1038/sdata.2019.15>

The bundled sample contains the first 1,440 one-minute rows from `acad_build_mains.csv` in the public I-BLEND archive. The timestamps follow the paper's `Asia/Kolkata` conversion guidance. It is historical measured power, not current RVCE telemetry.

## Important interpretation notes

- Karnataka state-grid demand, all-India demand/generation, and historical building-meter data have separate displays and units.
- The Karnataka ledger can contain measured and estimated blocks. The app excludes estimates from the measured chart and shows the upstream source label for each latest reading.
- I-BLEND's power values are converted from watts to kilowatts for plotting. This is power, not energy. A one-minute interval energy estimate is not presented as billed kWh.
- Demo cost and emissions values use illustrative constants only. Replace them with an approved tariff and a source-matched emissions factor before making impact claims.
- Previously stored MAPE values are not reported as validated because the saved model artifact was not evaluated using a chronological holdout.
- `1.html`, `script.js`, and `style.css` are a separate solar-yield calculator prototype that remains in the source repository; the GridWise Streamlit app does not load them.
