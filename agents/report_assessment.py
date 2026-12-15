"""Supplementary descriptive assessment; deterministic classifications remain authoritative."""
import json
from analyzers.behavioral_intelligence import analyze


def structured(value, kind):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return kind()
    return value if isinstance(value, kind) else kind()


def assessment_sections(manifest, telemetry_loader=None):
    findings, hypotheses, actions = analyze(manifest, telemetry_loader)
    significant, conclusions = [], []
    for c in manifest.get('correlations', []):
        status = c.get('status')
        if status not in ('CONFLICTING', 'INSUFFICIENT'):
            continue
        cid = c.get('finding_id', 'Correlation')
        significant.append(f'{cid}: {status}. {c.get("summary", "")}')
        if status == 'CONFLICTING':
            conclusions.append(f'{cid}: the reported association is inconsistent on the tested criterion; do not treat the artifacts as corroborating that criterion.')
            actions.append(f'{cid}: verify source provenance, device identifiers, clock offsets and the original metadata before attributing the discrepancy to alteration.')
    for item in manifest.get('evidence_items', []):
        a = item.get('analysis') or {}; x = a.get('extracted') or {}; eid = item.get('evidence_id', 'Unknown')
        if a.get('status') not in ('recovered', 'partial'):
            continue
        assessment = x.get('tamper_assessment')
        if assessment in ('ANOMALY_DETECTED', 'SUSPICIOUS', 'STRONGLY_SUSPICIOUS'):
            significant.append(f'{eid}: deterministic assessment: {assessment}.')
            for finding in structured(x.get('tamper_findings'), list):
                if isinstance(finding, dict):
                    rule = finding.get('rule_id', 'Finding')
                    significant.append(f'{eid}: {rule} ({finding.get("severity", "unknown")}): {finding.get("summary", "")}')
            conclusions.append(f'{eid}: flagged telemetry requires corroboration before relying on the affected intervals; the classification does not establish deliberate alteration.')
            actions.append(f'{eid}: inspect flagged source rows and adjacent samples; compare independent controller logs and sensor records to distinguish recording or sensor faults from alteration.')
        if x.get('communication_assessment'):
            significant.append(f'{eid}: communication assessment: {x["communication_assessment"]}.')
            for rule, count in structured(x.get('communication_rule_counts'), dict).items():
                if isinstance(count, (int, float)) and count > 0:
                    significant.append(f'{eid}: {rule}: {count} flagged rows (rules may overlap).')
                    actions.append(f'{eid}: inspect rows flagged by {rule} against endpoint logs and authorized activity.')
    if any('Widely separated' in f for f in findings):
        conclusions.append('Treat geographically separated recordings as distinct candidate activity groups until provenance establishes a relationship.')
    return [
        ('Significant forensic findings', significant or ['No significant findings identified by this supplementary assessment; consult the authoritative examination results.']),
        ('Recorded flight behavior', findings or ['Insufficient recovered behavioral measurements.']),
        ('Interpretation and uncertainty', hypotheses or ['No additional behavioral interpretation supported by recovered measurements.']),
        ('Intent and attribution limitations', ['The available evidence does not reliably establish flight purpose, authorization, operator identity or malicious intent. Such determinations require corroborating operational context and independently established ground truth.']),
        ('Investigative recommendations', list(dict.fromkeys(actions)) or ['Recover mission, media and controller records where available.']),
        ('Investigative conclusion', conclusions or ['No additional case-specific conclusion is supported by the supplementary measurements.'])]
