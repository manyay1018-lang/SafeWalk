"""Condition-aware route search over the locally imported Bengaluru graph."""
from __future__ import annotations

import heapq
import math
import sqlite3
from datetime import datetime, timezone
from contextlib import closing
from pathlib import Path

_CACHE = {}
_ROAD_FACTOR = {"footway": 0.92, "pedestrian": 0.92, "path": 0.95, "residential": 1.0,
                "living_street": 0.96, "service": 1.04, "tertiary": 1.12, "secondary": 1.22,
                "primary": 1.45, "trunk": 1.8, "motorway": 2.2}


def _edge_cost(length, kind, preference, coords, observations):
    """Apply only preferences supported by the local road and report data."""
    if preference == "shortest":
        factor = 1.0
    elif preference == "main_roads":
        factor = {"primary": .72, "secondary": .82, "tertiary": .94,
                  "residential": 1.0, "living_street": 1.08, "service": 1.18,
                  "footway": 1.30, "pedestrian": 1.30, "path": 1.30}.get(kind, 1.0)
    else:
        factor = _ROAD_FACTOR.get(kind, 1.08)
        if preference == "condition":
            factor *= .95 if kind in ("footway", "pedestrian", "path") else 1.08
    penalty = _observation_cost(coords, length, observations) if preference == "reported_conditions" else 0.0
    return length * factor + penalty


def _graph(path: Path):
    key = str(path.resolve())
    if key in _CACHE:
        return _CACHE[key]
    with closing(sqlite3.connect(path)) as db:
        nodes = {int(i):(float(lon),float(lat)) for i,lon,lat in db.execute("SELECT id,lon,lat FROM nodes")}
        edges = list(db.execute("SELECT u,v,highway,length,lon1,lat1,lon2,lat2 FROM edges"))
    adj = {}
    for u,v,kind,length,lon1,lat1,lon2,lat2 in edges:
        edge = (int(v), max(1.0,float(length)), str(kind), (float(lon1),float(lat1),float(lon2),float(lat2)))
        adj.setdefault(int(u), []).append(edge)
        # Keep the directed u→v edges supplied by the OSMnx export, including one-way constraints.
    _CACHE[key] = (nodes,adj)
    return nodes,adj


def _distance(a,b):
    return ((a[0]-b[0])*111320*math.cos(math.radians((a[1]+b[1])/2)))**2 + ((a[1]-b[1])*110540)**2


def _nearest(nodes, point):
    return min(nodes, key=lambda node: _distance(nodes[node],point))


def _report_index(reports_db):
    index={}
    if not reports_db or not Path(reports_db).exists(): return index
    with closing(sqlite3.connect(reports_db)) as db:
        try: rows=db.execute("SELECT r.latitude,r.longitude,r.severity,r.observed_at,r.created_at,r.verification_status,(SELECT MAX(0,SUM(CASE WHEN c.confirmation='present' THEN 1 ELSE -1 END)) FROM report_confirmations c WHERE c.report_id=r.id) confirmations FROM reports r WHERE r.observation_kind='environmental' AND r.verification_status!='rejected'").fetchall()
        except sqlite3.OperationalError: return index
    now=datetime.now(timezone.utc)
    for lat,lon,severity,observed_at,created_at,verification_status,confirmations in rows:
        try:
            stamp=datetime.fromisoformat(str(observed_at or created_at).replace("Z","+00:00"))
            if stamp.tzinfo is None: stamp=stamp.replace(tzinfo=timezone.utc)
            age_days=max(0,(now-stamp.astimezone(timezone.utc)).total_seconds()/86400)
            if age_days>180: continue
            verified_factor=1.4 if verification_status=="verified" else 1.0
            adjusted=min(5.0,max(1.0,min(5.0,float(severity)))*math.exp(-age_days/90)*(1+0.2*min(3,int(confirmations or 0)))*verified_factor)
        except (TypeError,ValueError):
            adjusted=max(1.0,min(5.0,float(severity)))*.35
        index.setdefault((math.floor(lat/.002),math.floor(lon/.002)),[]).append((lat,lon,adjusted))
    return index


def _observation_cost(coords, length, observations):
    if not observations: return 0.0
    lon=(coords[0]+coords[2])/2; lat=(coords[1]+coords[3])/2
    cell_lat,cell_lon=math.floor(lat/.002),math.floor(lon/.002)
    penalty=0.0
    for y in range(cell_lat-1,cell_lat+2):
        for x in range(cell_lon-1,cell_lon+2):
            for rlat,rlon,severity in observations.get((y,x),()):
                distance=math.sqrt(_distance((lon,lat),(rlon,rlat)))
                if distance<100:
                    penalty=max(penalty,length*(severity/5)*.35*(1-distance/100))
    return penalty


def _dijkstra(nodes, adj, source, target, preference, observations=None, blocked=None):
    queue=[(0.0,source)]; dist={source:0.0}; parent={}
    while queue:
        cost,node=heapq.heappop(queue)
        if cost != dist.get(node): continue
        if node == target: break
        for nxt,length,kind,coords in adj.get(node,()):
            if blocked == (node,nxt): continue
            candidate=cost + _edge_cost(length,kind,preference,coords,observations)
            if candidate < dist.get(nxt,float("inf")):
                dist[nxt]=candidate; parent[nxt]=(node,length,coords); heapq.heappush(queue,(candidate,nxt))
    if target not in dist: return None
    path=[]; cursor=target
    while cursor != source:
        prev,length,coords=parent[cursor]; path.append((prev,cursor,length,coords)); cursor=prev
    path.reverse()
    return path,dist[target]


def calculate_routes(db_path, start, end, preference="balanced", reports_db=None):
    if preference not in {"balanced", "shortest", "main_roads", "condition", "reported_conditions"}:
        raise ValueError("Choose balanced, shortest, main_roads, condition, or reported_conditions")
    nodes,adj=_graph(Path(db_path))
    if not nodes: raise ValueError("Road graph is empty")
    source,target=_nearest(nodes,(start[1],start[0])),_nearest(nodes,(end[1],end[0]))
    if source == target: raise ValueError("Start and destination snap to the same road point")
    observations=_report_index(reports_db)
    try:
        import networkx as nx
    except ImportError:
        try:
            from backend.compat import append_project_venv_site_packages
            append_project_venv_site_packages()
            import networkx as nx
        except ImportError:
            nx = None
    path=None
    if nx is not None:
        graph=nx.DiGraph()
        for u,neighbors in adj.items():
            for v,length,kind,coords in neighbors:
                graph.add_edge(u,v,weight=_edge_cost(length,kind,preference,coords,observations))
        try:
            node_path=nx.shortest_path(graph,source,target,weight="weight",method="dijkstra")
        except nx.NetworkXNoPath as exc:
            raise ValueError("No connected pedestrian route found between those points") from exc
        path=[]
        for u,v in zip(node_path,node_path[1:]):
            length,kind,coords=min((e[1],e[2],e[3]) for e in adj[u] if e[0]==v)
            path.append((u,v,length,coords))
        cost=nx.shortest_path_length(graph,source,target,weight="weight",method="dijkstra")
        networkx_used=True
    else:
        primary=_dijkstra(nodes,adj,source,target,preference,observations)
        if not primary: raise ValueError("No connected pedestrian route found between those points")
        path,cost=primary
        networkx_used=False
    geometry=[[path[0][3][0],path[0][3][1]]]+[[edge[3][2],edge[3][3]] for edge in path]
    alternatives=[]
    # Find one distinct option by removing the most expensive segment from the primary path.
    ranked=sorted(path,key=lambda e:e[2],reverse=True)[:8]
    for u,v,_,_ in ranked:
        candidate=_dijkstra(nodes,adj,source,target,preference,observations,(u,v))
        if candidate and candidate[0] != path:
            altpath,altcost=candidate
            altcoords=[[altpath[0][3][0],altpath[0][3][1]]]+[[e[3][2],e[3][3]] for e in altpath]
            alternatives.append({"coordinates":altcoords,"distance_m":round(sum(e[2] for e in altpath),1),"assessment":"Mapped infrastructure weighting only; not a personal-safety prediction."})
            break
    report_db = Path(reports_db) if reports_db else Path("datasets/processed/safewalk.db")
    report_count=0
    if report_db.exists():
        with closing(sqlite3.connect(report_db)) as db:
            try: report_count=db.execute("SELECT COUNT(*) FROM reports WHERE observation_kind='environmental' AND verification_status!='rejected'").fetchone()[0]
            except sqlite3.OperationalError: report_count=0
    distance=round(sum(edge[2] for edge in path),1)
    primary={"coordinates":geometry,"distance_m":distance,"estimated_minutes":round(distance/80),"weighted_cost":round(cost,1),
             "preference":preference,"reason":{"shortest":"Minimizes mapped walking distance.","main_roads":"Favors mapped larger road classes; lighting and pedestrian quality are not measured.",
             "condition":"Favors mapped footways and pedestrian paths.","reported_conditions":"Avoids nearby submitted environmental observations where available.",
             "balanced":"Balances road class and walking access."}.get(preference,"Balances road class and walking access."),
             "assessment":"Environmental observations are incomplete. This route is not labeled safe.","environmental_reports_considered":report_count}
    alternatives=[{**item,"estimated_minutes":round(item["distance_m"]/80),"preference":"avoid_primary_segment",
                   "reason":"Alternative generated by excluding a segment from the primary route."} for item in alternatives]
    return {"route":primary,"alternatives":alternatives,"routes":[primary,*alternatives],"algorithm":"Dijkstra","graph_nodes":len(nodes),"graph_edges":sum(map(len,adj.values())),
            "networkx_available":networkx_used,"routing_engine":"NetworkX Dijkstra" if networkx_used else "stdlib Dijkstra fallback",
            "offline_data":True,"preference":preference}
