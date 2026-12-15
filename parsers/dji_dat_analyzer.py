"""Read-only DJI DAT header examination. No telemetry decoding."""

import json
import re
from pathlib import Path


def examine_dat(path, source_name=None):
    path = Path(path)

    with path.open("rb") as stream:
        header = stream.read(4096)

    signature = b"DJI_LOG_V3"
    signature_offset = header.find(signature)

    build_match = re.search(
        rb"BUILD [A-Za-z]{3} \d{1,2} \d{4} "
        rb"\d{2}:\d{2}:\d{2}",
        header,
    )

    recognized = signature_offset >= 0

    return {
        "source_file": source_name or path.name,
        "size_bytes": path.stat().st_size,
        "format_indicator": (
            "DJI_LOG_V3" if recognized else "unidentified"
        ),
        "signature_offset": (
            signature_offset if recognized else None
        ),
        "build_string": (
            build_match.group().decode("ascii")
            if build_match else None
        ),
        "first_16_bytes_hex": header[:16].hex(),
        "telemetry_decoded": False,
        "status": (
            "header_identified"
            if recognized else "format_unidentified"
        ),
        "limitations": [
            "Header recognition is not telemetry decoding.",
            "Build timestamp is not a verified flight timestamp.",
            "GPS, altitude, and flight events have not been decoded.",
        ],
    }


def analyze_manifest(manifest_path, output_path):
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())

    results = []

    for item in manifest:
        if item.get("status") != "extracted":
            continue

        source = item.get("source_path", "")

        if not re.fullmatch(
            r"/FLY\d{3}\.DAT",
            source,
            re.IGNORECASE,
        ):
            continue

        try:
            results.append(
                examine_dat(item["output_path"], source)
            )
        except Exception as exc:
            results.append({
                "source_file": source,
                "status": "examination_failed",
                "error": str(exc),
            })

    report = {
        "examined_count": len(results),
        "recognized_count": sum(
            r["status"] == "header_identified"
            for r in results
        ),
        "telemetry_decoded": False,
        "files": results,
    }

    Path(output_path).write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    return report


if __name__ == "__main__":
    base = Path("cases/Memory_Integration_Test/analysis/E001")

    report = analyze_manifest(
        base / "artifact_extraction_manifest.json",
        base / "dji_dat_examination.json",
    )

    print("Examined:", report["examined_count"])
    print("Recognized:", report["recognized_count"])

    for item in report["files"]:
        print(
            item["source_file"],
            "|", item["status"],
            "|", item.get("format_indicator", ""),
        )
