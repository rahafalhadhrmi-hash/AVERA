import json
import re
from pathlib import Path


def analyze_dji_logs(log_paths):
    findings = []
    warnings = []

    for source_name, path in log_paths.items():
        path = Path(path)

        if not path.exists():
            warnings.append({
                "source": source_name,
                "warning": "File not found"
            })
            continue

        text = path.read_text(
            encoding="utf-8",
            errors="replace"
        )

        current_flight = None

        for line_number, line in enumerate(
            text.splitlines(), 1
        ):
            evidence = {
                "source": source_name,
                "line": line_number,
                "raw": line,
            }

            flight_match = re.search(
                r'New fly data created"([^"]+)"',
                line
            )

            if flight_match:
                current_flight = flight_match.group(1)
                findings.append({
                    **evidence,
                    "type": "flight_file_created",
                    "flight_file": current_flight,
                })
                continue

            radius_match = re.search(
                r'g_config\.flying_limit\.max_radius'
                r'"\s+to\s+([\d.]+)',
                line
            )

            if radius_match:
                findings.append({
                    **evidence,
                    "type": "configuration_change",
                    "parameter": "max_radius",
                    "recorded_value": float(
                        radius_match.group(1)
                    ),
                    "unit": "not independently verified",
                    "flight_file_context": current_flight,
                })
                continue

            for key in (
                "time", "worktime", "pos",
                "miles", "fly_area", "spry_area"
            ):
                match = re.match(
                    rf"^{key}:\s*(.*)$",
                    line
                )

                if match:
                    findings.append({
                        **evidence,
                        "type": "flight_attribute",
                        "attribute": key,
                        "recorded_value": match.group(1),
                        "flight_file_context": current_flight,
                    })
                    break

            if "manual mode" in line.lower():
                findings.append({
                    **evidence,
                    "type": "flight_mode",
                    "recorded_value": "manual",
                    "flight_file_context": current_flight,
                })

    return {
        "findings": findings,
        "warnings": warnings,
        "finding_count": len(findings),
    }


if __name__ == "__main__":
    base = Path("extraction_test")

    result = analyze_dji_logs({
        "PARAM.LOG": base / "artifact_000004.log",
        "USER.LOG": base / "artifact_000005.log",
    })

    output = base / "dji_log_findings.json"

    output.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8"
    )

    print("Findings:", result["finding_count"])
    print("Warnings:", len(result["warnings"]))
    print("Saved:", output)

    for finding in result["findings"][:12]:
        print(
            finding["source"],
            "line", finding["line"],
            finding["type"],
            finding.get("recorded_value", "")
        )
