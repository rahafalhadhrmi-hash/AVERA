"""Read-only behavioral reconstruction from recovered telemetry; no intent labels."""
import math
import statistics
from datetime import datetime
from numbers import Real


def number(v):
    return isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v)


def date(v):
    if not isinstance(v, str):
        return None
    try:
        d = datetime.fromisoformat(v.replace('Z', '+00:00'))
        return d if d.tzinfo is not None else None
    except ValueError:
        return None


def distance(a, b):
    p, q = map(math.radians, (a[0], b[0]))
    h = math.sin((q-p)/2)**2 + math.cos(p)*math.cos(q)*math.sin(math.radians(b[1]-a[1])/2)**2
    return 6371000*2*math.asin(math.sqrt(min(1,max(0,h))))


def analyze(manifest, telemetry_loader=None):
    findings, hypotheses, actions, sessions = [], [], [], []
    for item in manifest.get('evidence_items', []):
        a = item.get('analysis') or {}
        if a.get('status') not in ('recovered','partial'): continue
        x = a.get('extracted') or {}
        if 'telemetry' not in (a.get('capabilities') or []) and 'valid_timestamp_rows' not in x: continue
        eid = str(item.get('evidence_id','Unknown'))
        start,end = date(x.get('time_start')),date(x.get('time_end'))
        n = x.get('valid_timestamp_rows')
        if start and end and end >= start and number(n) and n > 1:
            span=(end-start).total_seconds()
            findings.append(f'{eid}: recorded timestamp coverage {span:.1f} s across {n} valid timestamps; not established airborne duration.')
            if span/(n-1)>10:
                hypotheses.append(f'{eid}: mean timestamp spacing {span/(n-1):.1f} s suggests sparse sampling or recording interruptions; inspect individual gaps before reconstructing continuity.')
        keys=('latitude_min','latitude_max','longitude_min','longitude_max')
        vals=[x.get(k) for k in keys]
        gps=x.get('valid_gps_rows',0)
        if number(gps) and gps>=2 and all(number(v) for v in vals):
            lo,hi,west,east=vals
            if -90<=lo<=hi<=90 and -180<=west<=east<=180 and east-west<=180:
                center=((lo+hi)/2,(west+east)/2)
                extent=distance((lo,west),(hi,east))
                findings.append(f'{eid}: GPS bounding-box diagonal approximately {extent:.1f} m (not route length).')
                sessions.append((eid,center,start,end,extent))
                if extent<=200:
                    actions.append(f'{eid}: compare altitude, velocity, flight-state and controller records to distinguish ground recording from localized flight.')
                    hypotheses.append(f'{eid}: geographically concentrated samples are consistent with localized activity or stationary recording; the samples alone cannot distinguish ground recording from airborne movement.')
        elif gps==0 and x.get('min_altitude_m')==0 and x.get('max_altitude_m')==0:
            hypotheses.append(f'{eid}: zero recorded altitude and absent usable GPS are consistent with initialization or stationary recording, but do not establish ground status.')
        if telemetry_loader:
            try:
                df=telemetry_loader(item)
                if df is not None and {'latitude','longitude','timestamp'}.issubset(df.columns):
                    import pandas as pd
                    lat=pd.to_numeric(df.latitude,errors='coerce'); lon=pd.to_numeric(df.longitude,errors='coerce')
                    # Numeric source time has unknown units; do not infer seconds.
                    raw=df.timestamp.astype(str)
                    t=pd.to_datetime(raw.where(raw.str.contains(r'\d{4}-\d{2}-\d{2}',regex=True)),errors='coerce',utc=True)
                    gaps=t.diff().dt.total_seconds(); positive=gaps[gaps>0]
                    if len(positive)>=3:
                        typical=float(positive.median()); largest=float(positive.max())
                        findings.append(f'{eid}: median positive sample interval {typical:.2f} s; largest {largest:.2f} s.')
                        if largest>max(10,10*typical):
                            if start and end and (end-start).total_seconds()>0:
                                findings.append(f'{eid}: largest adjacent gap is {largest/(end-start).total_seconds():.1%} of summary timestamp coverage; coverage is not continuous observation.')
                            actions.append(f'{eid}: inspect the largest timestamp gap ({largest:.2f} s) against adjacent logs and power records; do not interpolate activity across it.')
                    valid=lat.between(-90,90)&lon.between(-180,180)&~((lat==0)&(lon==0))
                    if valid.sum()>=3:
                        steps=[distance((lat.iloc[i-1],lon.iloc[i-1]),(lat.iloc[i],lon.iloc[i])) for i in range(1,len(df)) if valid.iloc[i-1] and valid.iloc[i] and pd.notna(gaps.iloc[i]) and 0<gaps.iloc[i]<=10]
                        if steps: findings.append(f'{eid}: {sum(steps):.1f} m cumulative GPS displacement over {len(steps)} adjacent valid sample pairs at intervals up to 10 s; GPS noise may contribute.')
            except (OSError,ValueError,TypeError,KeyError,OverflowError) as exc:
                actions.append(f'{eid}: normalized telemetry could not be analyzed ({type(exc).__name__}); review derived artifact availability.')
    near=[]; far=[]
    for i,(a,p,s,e,_) in enumerate(sessions):
        for b,q,u,v,_ in sessions[i+1:]:
            d=distance(p,q)
            if d<=1000:
                near.append(f'{a}/{b} ({d:.0f} m)')
                if s and e and u and v and e>=s and v>=u:
                    gap=max((u-e).total_seconds(),(s-v).total_seconds())
                    if 0<=gap<=86400: findings.append(f'{a}/{b}: nearby GPS centers and {gap:.0f} s between recorded intervals; candidate related sessions, not proven same device.')
            elif d>=100000: far.append(f'{a}/{b} ({d/1000:.0f} km)')
    if near: findings.append('Nearby recording pairs (GPS bounding-box centers within 1 km): '+ '; '.join(near)+'.')
    if far:
        findings.append('Widely separated recording pairs: '+ '; '.join(far)+'.')
        hypotheses.append('Multiple geographic operating areas or mixed acquisitions are plausible; a common continuous flight is not established.')
        actions.append('Partition evidence by geographic area and verify acquisition provenance, aircraft identifiers and clock settings before linking sessions.')
    if near: actions.append('Compare nearby sessions with mission plans, media timestamps and controller identifiers to test recurring site activity.')
    return findings,hypotheses,actions
