"""Native DJI DAT processing through the validated DatCon Java bridge."""

from pathlib import Path
import hashlib
import json
import os
import subprocess
import shutil
import tempfile
from datetime import datetime, timezone

from core.examination_schema import EvidenceAnalysis
from parsers.datcon_evidence_adapter import (
    is_datcon_csv,
    process_datcon_csv,
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def process_dji_dat(evidence_path, case_dir, evidence_id="E001"):
    evidence_path = Path(evidence_path).resolve()
    case_dir = Path(case_dir).resolve()

    integrity = {}
    try:
        integrity = {
            "sha256": sha256_file(evidence_path),
            "size_bytes": evidence_path.stat().st_size,
        }

        project_root = Path(__file__).resolve().parents[1]
        bridge_dir = project_root / "experiments" / "datcon_integration"

        jar = Path(
            os.environ.get(
                "AVERA_DATCON_JAR",
                str(
                    Path.home()
                    / "Downloads"
                    / "DatCon.4.3.0"
                    / "DatCon.4.3.0.jar"
                ),
            )
        ).expanduser().resolve()

        if not jar.is_file():
            raise FileNotFoundError(
                "DatCon JAR not found. Set AVERA_DATCON_JAR."
            )

        if not (bridge_dir / "AveraDatBridge.class").is_file():
            raise FileNotFoundError(
                "Compiled AveraDatBridge.class not found."
            )

        case_dir.mkdir(parents=True, exist_ok=True)
        target_parent = case_dir / "derived" / evidence_id
        target_parent.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(
            prefix="datcon_",
            dir=target_parent,
        ) as temp_dir:
            temp_dir = Path(temp_dir)

            command = [
                "java",
                "-Djava.awt.headless=true",
                "-cp",
                os.pathsep.join([str(jar), str(bridge_dir)]),
                "AveraDatBridge",
                str(evidence_path),
                str(temp_dir),
            ]

            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )

            csv_path = temp_dir / (evidence_path.stem + ".csv")

            if completed.returncode != 0:
                raise RuntimeError(
                    "DatCon bridge failed: "
                    + completed.stderr[-2000:]
                )

            if not csv_path.is_file() or not is_datcon_csv(csv_path):
                raise RuntimeError(
                    "DatCon did not produce a recognized telemetry CSV."
                )

            # Analyze the generated CSV while the temporary files exist.
            result = process_datcon_csv(
                evidence_path=csv_path,
                case_dir=case_dir,
                evidence_id=evidence_id,
            )

            if result.status != "recovered":
                raise RuntimeError(
                    "DatCon CSV analysis failed: "
                    + str(result.status_reason)
                )

            # Preserve decoder outputs as derived evidence.
            retained_dir = target_parent / "datcon_decoder_outputs"
            retained_dir.mkdir(parents=True, exist_ok=True)

            retained = {}
            for suffix, label in [
                (".csv", "decoded_csv"),
                (".log.txt", "event_log"),
                (".config.txt", "configuration_log"),
            ]:
                original = temp_dir / (evidence_path.stem + suffix)
                if original.is_file():
                    destination = retained_dir / original.name
                    shutil.copy2(original, destination)
                    retained[label] = {
                        "path": str(destination),
                        "sha256": sha256_file(destination),
                        "size_bytes": destination.stat().st_size,
                    }

            provenance = {
                "source_file": evidence_path.name,
                "source_sha256": integrity["sha256"],
                "source_size_bytes": integrity["size_bytes"],
                "decoder": "DatCon",
                "decoder_version": "4.3.0",
                "decoder_jar_sha256": sha256_file(jar),
                "bridge": "AveraDatBridge",
                "sampling_rate_hz": 30,
                "smart_time_axis": False,
                "time_offset": 0,
                "csv_sha256": sha256_file(csv_path),
                "retained_decoder_outputs": retained,
                "conversion_stdout": completed.stdout,
                "conversion_stderr": completed.stderr,
                "examined_at_utc": datetime.now(timezone.utc).isoformat(),
            }

            provenance_path = (
                target_parent / "datcon_conversion_provenance.json"
            )
            provenance_path.write_text(
                json.dumps(provenance, indent=2),
                encoding="utf-8",
            )

            result.source_file = evidence_path.name
            result.extension = ".dat"
            result.evidence_class = "telemetry"
            result.evidence_format = "DJI_DAT"
            result.integrity = integrity
            result.parser_name = "dji_dat_native_adapter"
            result.parser_version = "0.1"

            result.artifacts[
                "datcon_conversion_provenance"
            ] = str(provenance_path)

            for label, details in retained.items():
                result.artifacts[
                    "datcon_" + label
                ] = details["path"]

            result.limitations.append(
                "Native DAT decoding was performed by DatCon 4.3.0."
            )
            result.limitations.append(
                "A matching conversion does not independently validate "
                "the accuracy of decoded telemetry or absolute timestamps."
            )

            return result

    except Exception as exc:
        return EvidenceAnalysis(
            evidence_id=evidence_id,
            source_file=evidence_path.name,
            extension=".dat",
            evidence_class="telemetry",
            evidence_format="DJI_DAT",
            status="failed",
            status_reason="Native DJI DAT decoding failed.",
            integrity=integrity,
            parser_name="dji_dat_native_adapter",
            parser_version="0.1",
            error=str(exc),
        )
