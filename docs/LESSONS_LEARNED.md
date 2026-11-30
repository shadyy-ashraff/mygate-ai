# From notebook to live traffic — problems we hit and how we fixed them

This is the engineering log of the MyGate AI layer: every real problem we ran into between the
Kaggle notebook and a model that catches a live attack on the appliance, why it happened, how we
found it and what we changed. Ordered by when it happened.

**Where things stand (Nov 30, 2026):** a live `nmap -sS` scan from the lab is detected by the AI
layer as `portscan` with probability **0.98**, using the unchanged v1.0.0 model. Brute force and
DoS still need live testing from a Kali attacker VM.

---

## Stage 1 — Turning the notebook into a pipeline

The starting point was a Kaggle notebook (`intrusion-detection-system.ipynb`) that trained several
models on CIC-IDS2017 with cuML on a GPU. It scored well, but several choices would have produced
a model that looks great offline and fails in production.

| # | Problem in the notebook | Why it matters | What we did |
|---|---|---|---|
| 1 | cuML / GPU only | The appliance VM has no GPU | scikit-learn only |
| 2 | Missing values filled with the median of **all** data before the split | Test-set statistics leak into training | `SimpleImputer` **inside** the Pipeline, fitted on train only |
| 3 | `StandardScaler` on tree models | Trees don't need scaling; one more artifact to ship and keep in sync | Removed |
| 4 | `LabelEncoder` over 15 original labels | Backend would need to decode integers; out-of-scope labels in the model | 4 string classes from `config.yaml` (`benign · portscan · brute_force · dos`); Web attacks, Bot, Infiltration, Heartbleed dropped |
| 5 | SMOTE | Synthetic flows that never existed on a wire | `class_weight="balanced_subsample"` |
| 6 | Best model chosen by weighted accuracy / F1 | Data is ~98 % benign: "everything is clean" scores 98 % while missing every attack | Selection by per-class recall, FPR and macro-F1 |
| 7 | `predict_proba(...).values[:, 0]` | cuDF-only code; benign index hard-coded | numpy output, benign column looked up by name |
| 8 | Saved 4 models + scaler + encoder + `.h5` | Nothing defines what the backend must load | One Pipeline (`model.pkl`) + `schema.json` contract |

## Stage 2 — Data problems

- **Duplicates.** ~331K duplicate rows. Deduplicated **before** the split, otherwise the same row
  lands in train and test and inflates the score.
- **Conflicting rows.** 1,438 rows have identical features but different labels. The model cannot
  separate them; they are reported, not "fixed".
- **Biased sampling.** CIC-IDS2017 files are in time order and attacks happen late in the day, so
  "first N rows" is almost all benign (the first 20K rows had 2 portscan flows). Quick runs use a
  random sample per file instead.
- **A frozen golden test set** (748,682 flows) so every future version is compared on exactly the
  same rows.

## Stage 3 — Packaging the model for the backend

- **Wheel, not files.** `mygate_ai-1.0.0-py3-none-any.whl` ships the model as package data with
  `load()` / `predict()` / `predict_many()`.
- **Integrity before unpickling.** `load()` checks the sha256 of `model.pkl` *before* `joblib.load`,
  because unpickling runs code.
- **Exact version pins.** A pickle from another scikit-learn version may load and silently give
  different answers, so `load()` refuses a mismatched version.
- **Latency.** Training uses all cores, but predicting one flow with `n_jobs=-1` took 14.6 ms vs
  2.7 ms with `n_jobs=1`. The shipped model uses `n_jobs=1`; `predict_many()` exists for DoS bursts.
- **Native types.** psycopg2 cannot store `numpy.float64`, so every returned value is a plain
  Python type.

## Stage 4 — Error analysis (offline)

- **Label noise.** 295 of the 298 high-confidence false positives sit in the Thursday-afternoon file
  and are classified `portscan`. That scenario includes an internal port scan that is labelled
  BENIGN — the model is probably right and the label wrong (not provable without the PCAP).
- **`dst_port` shortcut.** The most important feature (12.6 %). Every DoS attack in the dataset
  targets port 80, so the model may be learning "port + pattern" rather than behaviour.
- **Honest conclusion at the time:** macro-F1 0.998 is an upper bound until tested live.

## Stage 5 — Going live: the flow extractor

The backend captures traffic with the Python `cicflowmeter` 0.5.0. It did not behave like the Java
CICFlowMeter that produced the dataset.

| Problem | Symptom | Fix (in `FastFlowSession`) |
|---|---|---|
| Flows emitted only after 240 s of silence | No verdict for minutes | Idle timeout 5 s, active timeout 30 s, emit on FIN/RST |
| First packet counted twice | One SYN → `tot_fwd_pkts = 2`, `syn_flag_cnt = 2` | `_SingleCountFlow` starts with an empty packet list |
| Time features in **seconds** | `flow_duration = 0.00005` instead of `50` | `to_cic_units()` converts to **microseconds** |
| RST closed the wrong flows | During a scan, SYNs still waiting for a reply were emitted on their own | Emit only the closing packet's own flow key |

## Stage 6 — The Telegram flood

**Symptom:** ~100 Telegram alerts for one scan, all labelled `benign`.
**Cause:** every flow was stored as an attack, and the `alert_only` mode turned each one into an
ALERT — so all normal traffic produced messages.
**Fix:** flows below the 0.5 threshold are ignored, plus a 60 s cooldown per `(src_ip, label)`.

## Stage 7 — Dependency conflict on a teammate's machine

**Symptom:** `run_ai` crashed with `No module named 'cicflowmeter'`; installing it downgraded numpy
from 2.5.3 to 1.26.4 and broke the model's pins.
**Cause:** our own docs said `cicflowmeter==0.2.0`, an old version that requires `numpy<2` and has a
different API. The correct version (0.5.0) was only installed by a setup script, not listed in
`requirements.txt`.
**Fix:** `cicflowmeter==0.5.0` and `scapy==2.7.0` pinned in MyGate's `requirements.txt`; verified with
`pip check` on Python 3.12.

## Stage 8 — The real reason a live scan looked benign

**Symptom:** after all the fixes above, 99 correctly-built scan flows were all `benign`
(max probability 0.26). Suricata caught the scan; the model did not.

**Investigation:** we compared one lab flow with the 157,448 PortScan flows of the same shape
(1 packet each way) in `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv`. Duration, packet rate
and initial window (1024, nmap's signature) matched. Five features did not:

| Feature | CIC-IDS2017 | Live, before | Root cause |
|---|---|---|---|
| `totlen_fwd_pkts` | 0 or 2 | 60 | Java counts **payload**; Python counts the whole packet |
| `totlen_bwd_pkts` | 6 | 54 | Java saw the RST on the wire **with Ethernet padding** (60-byte minimum frame) |
| `fwd_header_len` | 24 or 40 | 20 | Java counts the **TCP** header; Python the IP header |
| `pkt_len_mean` / `var` | 2–3.3 / 5.3–12 | 57 / 9 | Java's flow-wide stats include the **first packet twice**, with sample variance |
| `syn/rst/ack_flag_cnt` | 0 | 1 | The flag columns in CIC-IDS2017 do not mean "flag seen" (a SYN → RST/ACK flow has only PSH = 1) |

**Proof before changing code:** we edited that one flow's features to the Java definitions and ran
the real model on it: `benign 0.11` → `portscan 0.77`.

**Fix:** `to_java_definitions()` in `FastFlowSession` recomputes these features before a flow leaves
the extractor. Flags copy the dataset's dominant pattern (TCP: PSH = 1, rest 0) — an approximation,
since flags carry only ~2.5 % of the model's importance.

**Result:** a simulated SYN → RST/ACK flow now matches the dataset exactly and scores
`portscan 0.98`; simulated HTTP/HTTPS/SSH/DNS flows stay benign (≤ 0.28). On the real VM,
`nmap -sS -p 1-100` produced a Telegram alert: **AI · portscan · 98 %**. No retraining.

## Stage 9 — Operational gotchas

- **Two detectors, two processes.** `scripts.run_ids` sends Suricata alerts; `scripts.run_ai` sends AI
  alerts. Run both, or one of the layers is silent.
- **Log feedback loop over SSH.** `run_ai` printed every flow; printing over SSH created new flows,
  which were printed again. To fix: log benign flows at DEBUG only.
- **Timestamps in UTC** in Telegram messages. To fix: show local time.

---

## Lessons

1. **A 0.998 offline score is a hypothesis, not a result.** The first live test is the real evaluation.
2. **The feature extractor is part of the model.** Same names are not the same features — compare
   live values against training rows before blaming the model.
3. **Prove the cause on one sample before writing the fix.** Editing a single flow's features and
   re-running the model told us exactly which fix mattered.
4. **Pin everything, and keep the pins in one place** — docs that disagree with `requirements.txt`
   will be followed by someone.
5. **Document what is approximate.** The flag mapping is not exact, and that is written down.

## Still open

- Live tests for brute force (hydra) and DoS from a Kali VM.
- v1.1 experiments: drop flag features and `dst_port`; cross-dataset test on CIC-IDS2018.
- Move the Java-compatibility layer into the `mygate_ai` package so any consumer gets correct features.
- Fix `cicflowmeter_version` in `schema.json` and `INTEGRATION.md`.
