"""Case-wide advisory Claude triage; never changes forensic routing or coverage."""
from __future__ import annotations
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
from core.evidence_router import identify_evidence

VERSION = 'AVERA case triage 0.1'
PROMPT = '''You plan forensic examination order from an extension-based inventory only.
You have not inspected file contents. Never assert tampering, authorship, flight overlap,
or confirmed relationships. All IDs must appear exactly once in examination_order.
Use artifact IDs only; do not request raw files, paths, tools, or external actions.
Return only JSON with keys examination_order, priorities, relationships, limitations.
priorities maps each artifact ID to high, normal, or low.
relationships is a list of {artifact_ids, hypothesis, verification_step}; these are
UNVERIFIED hypotheses, never findings. Keep text short and evidence-agnostic.
limitations is a list of short strings.'''


def inventory_case(paths):
    """Create metadata-only inventory. Paths are kept locally, never in AI prompt."""
    items, local = [], {}
    for i, raw in enumerate(paths, 1):
        path = Path(raw)
        if not path.is_file():
            raise FileNotFoundError(path)
        identifier = f'A{i:04d}'
        route = identify_evidence(path.name, evidence_id=identifier)
        items.append({'artifact_id': identifier, 'extension': path.suffix.lower(),
                      'size_bytes': path.stat().st_size,
                      'deterministic_format': route.evidence_format,
                      'routing_status': route.status,
                      'signature_verified': False})
        local[identifier] = path
    if not items:
        raise ValueError('At least one artifact is required')
    if len(items) > 500:
        raise ValueError('Maximum 500 artifacts per case triage')
    return items, local


def validate_case_plan(plan, items):
    ids = {item['artifact_id'] for item in items}
    if not isinstance(plan, dict) or set(plan) != {'examination_order','priorities','relationships','limitations'}:
        raise ValueError('Invalid case plan schema')
    order = plan['examination_order']
    if not isinstance(order, list) or len(order) != len(ids) or set(order) != ids or len(order) != len(set(order)):
        raise ValueError('Every artifact must appear exactly once')
    priorities = plan['priorities']
    if not isinstance(priorities, dict) or set(priorities) != ids or any(p not in {'high','normal','low'} for p in priorities.values()):
        raise ValueError('Invalid priorities')
    relationships = plan['relationships']
    if not isinstance(relationships, list) or len(relationships) > 30:
        raise ValueError('Invalid relationships')
    for rel in relationships:
        if not isinstance(rel, dict) or set(rel) != {'artifact_ids','hypothesis','verification_step'}:
            raise ValueError('Invalid relationship fields')
        involved = rel['artifact_ids']
        if not isinstance(involved, list) or not 2 <= len(involved) <= 10 or len(set(involved)) != len(involved) or not set(involved) <= ids:
            raise ValueError('Invalid relationship artifact references')
        for key in ('hypothesis','verification_step'):
            if not isinstance(rel[key], str) or not 1 <= len(rel[key]) <= 300:
                raise ValueError('Invalid relationship text')
    limitations = plan['limitations']
    if not isinstance(limitations, list) or len(limitations) > 15 or any(not isinstance(x,str) or len(x) > 300 for x in limitations):
        raise ValueError('Invalid limitations')
    return plan


def plan_case(paths, *, mode='off', client=None, model=None):
    if mode not in {'off','claude'}:
        raise ValueError('mode must be off or claude')
    items, local = inventory_case(paths)
    ids = [item['artifact_id'] for item in items]
    fallback = {'examination_order': ids, 'priorities': {i:'normal' for i in ids},
                'relationships': [], 'limitations':['Metadata-only inventory; relationships not verified.']}
    record = {'version':VERSION, 'created_at_utc':datetime.now(timezone.utc).isoformat(),
              'inventory':items, 'requested_mode':mode, 'effective_mode':'deterministic',
              'validation':'fallback', 'plan':fallback, 'error_type':None}
    if mode == 'claude':
        try:
            selected_model = model or os.getenv('ANTHROPIC_MODEL')
            if not selected_model:
                raise RuntimeError('Missing model')
            if client is None:
                if not os.getenv('ANTHROPIC_API_KEY'):
                    raise RuntimeError('Missing API key')
                from anthropic import Anthropic
                client = Anthropic(timeout=30.0, max_retries=0)
            response = client.messages.create(model=selected_model,
                max_tokens=min(4096, max(900, 100 * len(ids))),
                system=PROMPT, messages=[{'role':'user','content':json.dumps({'inventory':items})}])
            raw = ''.join(getattr(block,'text','') for block in response.content).strip()
            if raw.startswith('```'):
                raw = raw.split('\n',1)[-1].rsplit('```',1)[0].strip()
            record['plan'] = validate_case_plan(json.loads(raw), items)
            record['effective_mode'] = 'claude'
            record['validation'] = 'accepted'
        except Exception as exc:
            record['error_type'] = type(exc).__name__
    return record, local


def save_case_plan(record, output_dir):
    directory = Path(output_dir) / 'triage_audit'
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f'case_triage_{uuid4().hex}.json'
    with target.open('x', encoding='utf-8') as f:
        json.dump(record, f, indent=2, sort_keys=True)
    return target


def examine_case(paths, output_dir, *, mode='off', client=None, model=None):
    """Execute every artifact with existing deterministic parser dispatch.

    Triage affects order only. Each artifact receives a separate output folder.
    Existing single-artifact AI triage is disabled to avoid duplicate API calls.
    """
    from core.evidence_processor import process_evidence
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite: {output}')
    record, local = plan_case(paths, mode=mode, client=client, model=model)
    output.mkdir(parents=True)
    audit_path = save_case_plan(record, output)
    outcomes = []
    for artifact_id in record['plan']['examination_order']:
        destination = output / 'artifacts' / artifact_id
        destination.mkdir(parents=True)
        try:
            result = process_evidence(local[artifact_id], destination, evidence_id=artifact_id, triage_mode='off')
            outcomes.append({'artifact_id':artifact_id, 'status':result.status,
                             'evidence_format':result.evidence_format,
                             'error_type':type(result.error).__name__ if result.error else None})
        except Exception as exc:
            outcomes.append({'artifact_id':artifact_id, 'status':'failed',
                             'evidence_format':'UNKNOWN', 'error_type':type(exc).__name__})
    with (output / 'case_execution_summary.json').open('x', encoding='utf-8') as f:
        json.dump({'triage_audit':str(audit_path.relative_to(output)),
                   'outcomes':outcomes}, f, indent=2)
    return record, outcomes
