"""Transparent condition score and optional report anomaly detection prototype."""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Iterable


def condition_score(reports: Iterable[dict]) -> dict:
    rows=[r for r in reports if r.get("observation_kind","environmental")=="environmental" and r.get("verification_status")!="rejected"]
    if not rows:
        return {"score":None,"label":"insufficient observations","n":0,"fresh":0,"stale":0,
                "coverage":"none","meaning":"No environmental reports are available; this is not a safety rating."}
    # Severity is a user-submitted infrastructure observation; this is explicitly not crime risk.
    now=datetime.now(timezone.utc); weighted=[]; fresh=0; stale=0
    independent_confirmations=0
    for row in rows:
        stamp=row.get("observed_at") or row.get("created_at")
        weight=1.0
        if stamp:
            try:
                observed=datetime.fromisoformat(str(stamp).replace("Z","+00:00"))
                if observed.tzinfo is None: observed=observed.replace(tzinfo=timezone.utc)
                age_days=max(0.0,(now-observed.astimezone(timezone.utc)).total_seconds()/86400)
                fresh += age_days <= 30
                stale += age_days > 30
                weight=max(.01,math.exp(-age_days/90.0))
            except (TypeError,ValueError):
                stale += 1
                weight=.35
        confirmations=max(0,min(3,int(row.get("confirmation_count",row.get("confirmations",0)) or 0)))
        independent_confirmations+=confirmations
        # Confirmation count is an explicit, capped community signal, not proof of correctness.
        weight*=1+0.2*confirmations
        if row.get("verification_status")=="verified":weight*=1.4
        weighted.append((max(1,min(5,int(row.get("severity",1)))),weight))
    mean=sum(value*weight for value,weight in weighted)/sum(weight for _,weight in weighted)
    score=round(100*(1-(mean-1)/4),1)
    coverage="sparse" if len(rows)<5 else "community reports available"
    return {"score":score,"label":"reported condition indicator","n":len(rows),"fresh":fresh,"stale":stale,
            "independent_confirmations":independent_confirmations,
            "coverage":coverage,"meaning":"Severity is recency-weighted for reports with timestamps. This is not a validated safety score; reports may be incomplete, duplicated or outdated, and missing reports do not imply good conditions."}


def cluster_reports(reports: list[dict], eps: float = 0.5, min_samples: int = 3) -> dict:
    """Spatial DBSCAN with eps in kilometres; no clusters is a valid result."""
    if len(reports)<min_samples: return {"clusters":[],"noise":len(reports),"labels":[-1]*len(reports),"method":"DBSCAN (insufficient samples)"}
    try:
        from sklearn.cluster import DBSCAN
        import numpy as np
        points=np.radians([[float(r["latitude"]),float(r["longitude"])] for r in reports])
        labels=list(DBSCAN(eps=eps/6371.0,min_samples=min_samples,metric="haversine").fit_predict(points))
        method="Haversine DBSCAN (scikit-learn)"
    except (ImportError,ModuleNotFoundError):
        # Keep the demonstrator operational when a platform wheel is unavailable.
        points=[(float(r["latitude"]),float(r["longitude"])) for r in reports]
        def distance(a,b):
            lat1,lon1=map(math.radians,a); lat2,lon2=map(math.radians,b)
            h=math.sin((lat2-lat1)/2)**2+math.cos(lat1)*math.cos(lat2)*math.sin((lon2-lon1)/2)**2
            return 6371*2*math.asin(min(1,math.sqrt(h)))
        neighbors=[[j for j,other in enumerate(points) if distance(point,other)<=eps] for point in points]
        labels=[-2]*len(points); cluster_id=0
        for i in range(len(points)):
            if labels[i]!=-2: continue
            if len(neighbors[i])<min_samples:
                labels[i]=-1; continue
            labels[i]=cluster_id; queue=list(neighbors[i]); queued=set(queue); cursor=0
            while cursor<len(queue):
                j=queue[cursor]; cursor+=1
                if labels[j]==-1: labels[j]=cluster_id
                if labels[j]!=-2: continue
                labels[j]=cluster_id
                if len(neighbors[j])>=min_samples:
                    for k in neighbors[j]:
                        if k not in queued:
                            queue.append(k); queued.add(k)
            cluster_id+=1
        method="Haversine DBSCAN (stdlib fallback)"
    grouped={}
    for label,row in zip(labels,reports):
        if label>=0: grouped.setdefault(int(label),[]).append(row)
    return {"clusters":[{"cluster":key,"count":len(value)} for key,value in grouped.items()],"noise":sum(label<0 for label in labels),"labels":[int(label) for label in labels],"method":method}


def anomaly_detection(reports: list[dict], eps_km: float = 0.5, min_samples: int = 3) -> dict:
    """Flag spatially isolated observations as review candidates, never as confirmed anomalies."""
    if len(reports)<max(5,min_samples):
        return {"status":"insufficient_data","candidates":[],"n":len(reports),
                "meaning":"At least five reports are needed for a useful spatial anomaly screen."}
    result=cluster_reports(reports,eps=eps_km,min_samples=min_samples)
    if not result["clusters"]:
        return {"status":"insufficient_spatial_density","candidates":[],"n":len(reports),"method":result["method"],
                "meaning":"No dense cluster formed, so isolated points are not labeled anomalous from sparse data."}
    candidates=[]
    for index,label in enumerate(result["labels"]):
        if label<0:
            report=reports[index]
            candidates.append({"report_id":report.get("report_id",report.get("id")),"index":index,
                               "category":report.get("category"),"severity":report.get("severity")})
    return {"status":"review_candidates" if candidates else "no_candidates_detected","candidates":candidates,
            "n":len(reports),"method":result["method"],
            "meaning":"Spatially isolated community observations need human review; this is not a threat or crime anomaly label."}
