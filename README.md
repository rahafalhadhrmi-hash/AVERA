# AVERA

**Responsible AI-Assisted UAV Digital Forensic Examination with Verified Interpretation**

Academic research project — SEC 625, Fall 2026  
Zayed University

## Overview

AVERA is a Streamlit-based UAV digital forensic examination framework combining deterministic evidence processing, AI-assisted interpretation, citation verification, and forensic reporting.

The deterministic examination remains the authoritative analytical layer. AI-generated interpretations support, rather than replace, forensic examiner judgment.

## Key Features

- Forensic case creation and evidence management.
- SHA-256 evidence integrity verification.
- Format-specific evidence extraction and normalization.
- Deterministic telemetry tamper and anomaly detection.
- UAV communication anomaly detection.
- Cross-evidence correlation and ownership-related evidence analysis.
- Flight visualization and behavioral assessment.
- Automated AI-assisted forensic examination.
- Interactive Investigator Assistant.
- Citation and supported-value verification.
- PDF forensic report generation.
- Deterministic fallback when AI is unavailable or verification fails.

## Architecture

AVERA supports two complementary AI-assisted workflows:

1. AI Examiner: automated interpretation of recovered evidence and deterministic findings.
2. Investigator Assistant: interactive, evidence-grounded investigative questions and supplementary assessments.

AI-generated findings are advisory. Citation verification checks evidence references and supported values within its implemented scope; it does not guarantee complete semantic or interpretive correctness.

Unverified AI interpretations are excluded from verified report sections.

## Installation

Python 3.13 was used for final local regression testing.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Windows (PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Platform-specific forensic tools may require additional configuration.

## API Configuration

AI functionality requires an Anthropic API key and access to a supported Claude model.

Copy the configuration template:

```bash
cp .env.example .env
```

On Windows, use:

```powershell
Copy-Item .env.example .env
```

Configure the following variables in `.env`:

```dotenv
ANTHROPIC_API_KEY=your_api_key
ANTHROPIC_MODEL=your_available_model_id
```

Never publish or commit your API credentials.

AVERA supports deterministic examination without an API key. AI usage may incur external service charges.

## Running AVERA

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

## Examination Workflow

1. Create a forensic case.
2. Upload evidence.
3. Run deterministic examination.
4. Review evidence integrity, recovered information, findings, and visualizations.
5. Optionally enable AI-assisted examination.
6. Review citation verification results.
7. Use the Investigator Assistant for additional evidence-grounded questions.
8. Generate and download the forensic report.

## Evidence Support

The framework includes adapters and examination routes for:

- DJI TXT flight records.
- DJI DAT telemetry and DatCon-derived CSV records.
- CSV flight telemetry.
- UAV communication and intrusion-detection datasets.
- JPEG metadata.
- SQLite databases.
- ZIP acquisitions.
- Selected forensic disk-image formats.

Successful recovery depends on the evidence structure, parser capabilities, and available external tools.

Optional dependencies may include DatCon, Java, pytsk3, and pyewf/libewf. Their availability and compatibility vary by operating system.

The included DJI TXT decoding utility may also require platform-specific compatibility.

## Research Reproducibility

The benchmarks directory contains selected evaluation scripts, historical benchmark engines, metrics, and source-integrity records.

The research evaluates:

- Deterministic telemetry tamper detection.
- UAV communication anomaly detection.
- Cross-evidence correlation.
- Examination of real forensic evidence.
- AI-assisted interpretation and citation verification.

Large datasets, original forensic evidence, and case-specific outputs are excluded from this repository.

Reproducing the experiments requires the corresponding external datasets and documented experimental configurations.

## Automated Testing

Install the testing dependency:

```bash
python -m pip install pytest
```

Run the active test suite:

```bash
python -m pytest tests/ -q
```

Final local validation on 15 December 2026:

- Original application: 34 tests passed.
- Clean submission copy: 34 tests passed.
- Application launch: successful.
- DJI TXT deterministic examination: successful.
- Saved-copy evidence integrity verification: successful.
- AI-unavailable deterministic fallback: successful.

These results do not establish compatibility with every operating system or evidence format.

## Limitations

- Anomalies do not independently prove deliberate tampering or malicious activity.
- Evidence hashes establish saved-copy integrity from the point of hashing, not original-source authenticity.
- Citation verification does not establish complete semantic correctness.
- Flight behavior alone cannot reliably establish operator identity, mission purpose, criminal intent, or malicious objectives.
- Attribution and intent assessment require sufficient contextual and corroborating evidence.
- Missing telemetry and incomplete evidence constrain investigative conclusions.
- External forensic tools and optional dependencies may require additional installation.
- AVERA does not replace professional forensic judgment or independently validated chain-of-custody procedures.

## Repository Structure

- app.py — Streamlit application.
- run_avera.py — command-line entry point.
- agents/ — AI examination and investigative assistance.
- analyzers/ — deterministic and behavioral analysis.
- core/ — evidence processing and examination workflows.
- parsers/ — evidence-specific adapters.
- reporting/ — forensic report generation.
- visualization/ — evidence visualization.
- benchmarks/ — research evaluation resources.
- tests/ — automated regression tests.
- tools/ — supporting forensic utilities.
- validation/ — validation resources.
- requirements.txt — Python dependencies.
- .env.example — credential-free configuration template.

## Privacy and Responsible Use

Do not commit API credentials, uploaded evidence, generated case reports, private datasets, or local case directories.

Use AVERA only with evidence that you are authorized to examine.

## Academic Authors

- Alyazia Alshamsi
- Rahaf Al Hadhrami
- Shamma Alhameli

Zayed University — Fall 2026
