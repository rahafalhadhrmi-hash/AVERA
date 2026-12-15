"""Case-scoped investigative hypotheses, never a determination of intent."""
import hashlib
import json
from pathlib import Path

QUESTION = """Produce a Predictive Investigative Assessment with these headings:
Observed findings; Flight behavior and possible purpose; Competing hypotheses;
Intent and attribution; Predicted related evidence; Investigative recommendations.
Prioritize useful cross-artifact findings, cite each factual premise with exact
[EVIDENCE_ID::FIELD] citations and exact stored values. Keep recordings separate.
For each hypothesis explain supporting and conflicting evidence, missing evidence,
and a specific test that could distinguish it from alternatives. Label hypotheses
as plausible, contradicted or undetermined, never as verified facts. Consider
benign explanations as well as possible unauthorized activity where relevant.
Do not infer malicious intent, authorization, ownership or operator identity from
telemetry alone. Do not invent hovering, repeated visits, camera activity or
mission plans if the supplied fields do not establish them. Predicted related
evidence means artifacts to seek, not artifacts already recovered. If evidence
is sparse, abstain. Do not predict future criminal behavior. Do not assign
probabilities. Preserve all deterministic assessments and limitations."""

NOTICE = ("AI-generated investigative hypotheses — examiner review required. "
          "Citation checks do not establish semantic correctness or intent.")


def fingerprint(case_dir):
    root = Path(case_dir)
    paths = [root / 'evidence_manifest.json',
             root / 'analysis/examiner_features.csv',
             root / 'analysis/examiner_results.csv']
    # Include the actual descriptive context supplied to the assistant.
    from agents.flight_context_adapter import build_flight_context
    digest = hashlib.sha256()
    for path in paths:
        if path.name == 'evidence_manifest.json':
            data = json.loads(path.read_text())
            data.pop('report', None)
            payload = json.dumps(data, sort_keys=True, default=str).encode()
        else:
            payload = path.read_bytes()
        digest.update(hashlib.sha256(payload).digest())
    digest.update(build_flight_context(root).to_csv(index=False).encode())
    return digest.hexdigest()


def generate_assessment(case_dir, answerer=None):
    root = Path(case_dir)
    manifest = json.loads((root / 'evidence_manifest.json').read_text())
    if manifest.get('case_id') != root.name or manifest.get('memory_analysis_requires_reexamination'):
        raise ValueError('Case identity mismatch or re-examination required.')
    before = fingerprint(root)
    if answerer is None:
        from agents.investigator_assistant import answer_investigator_question
        answerer = answer_investigator_question
    result = answerer(root, QUESTION, history=None)
    if fingerprint(root) != before:
        raise RuntimeError('Examination changed during assessment; regenerate.')
    if result.get('verification_pass') is not True or result.get('status') != 'verified' or not str(result.get('answer', '')).strip():
        checks = (result.get('verification') or {}).get('checks', [])
        missing = sum(not c.get('exists', False) for c in checks)
        mismatch = sum(c.get('value_match') is False for c in checks)
        raise ValueError(f'Assessment withheld: citation checks did not pass ({len(checks)} checks, {missing} missing references, {mismatch} value mismatches).')
    record = {'schema_version': 1, 'case_id': root.name, 'fingerprint': before,
              'answer': result['answer'], 'status': 'hypotheses_review_required',
              'citation_checks_passed': True}
    target = root / 'analysis/predictive_assessment.json'
    temp = target.with_suffix('.tmp')
    temp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(target)
    return record


def load_assessment(case_dir):
    root = Path(case_dir)
    try:
        record = json.loads((root / 'analysis/predictive_assessment.json').read_text())
        manifest = json.loads((root / 'evidence_manifest.json').read_text())
        if (manifest.get('case_id') == root.name and not manifest.get('memory_analysis_requires_reexamination')
            and record.get('case_id') == root.name and record.get('schema_version') == 1
            and record.get('status') == 'hypotheses_review_required'
            and record.get('citation_checks_passed') is True
            and record.get('fingerprint') == fingerprint(root)
            and isinstance(record.get('answer'), str) and record['answer'].strip()):
            return record
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None
