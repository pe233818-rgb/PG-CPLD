## Sensorless TS-CTC — Plug & Play Benchmark

📄 Paper (Zenodo): [10.5281/zenodo.24746264](https://doi.org/10.5281/zenodo.24746264)

Sensorless Trigger-Selective Counter-Torque Control (TS-CTC) for multi-modal liquid sloshing suppression in transport vehicles. No internal tank sensors required.

### Quick start
```bash
pip install numpy matplotlib scipy
python plug_and_play_ts_ctc_amr.py

What's included
plug_and_play_ts_ctc_amr.py — single-file benchmark reproducing Figure 1 (A-D)
3-DOF multi-modal sloshing model (1,000 L IBC tank, 200 Hz)
Three control regimes: Standard PID, Always-ON Damping, Sensorless TS-CTC


Key results
61% peak slosh reduction vs. Standard PID
45% energy savings vs. Always-ON damping
Safe across 20%-90% tank fill levels without retuning


License
Code: see repository license file Paper: CC BY-NC 4.0
