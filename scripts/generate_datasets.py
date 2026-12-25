import argparse,csv,json,random,gzip,math
from pathlib import Path
from datetime import datetime,timedelta

def write(path, fields, rows):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'wt',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('data'));p.add_argument('--history-hospitals',type=int,default=100,help='0 means all hospitals');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rng=random.Random(42); features=json.loads(a.input.read_text(encoding='utf-8'))['features']; hospitals=[]; excluded=[]; seen=set(); ids=set()
    for f in features:
        t=f['properties']; oid=t.get('@id',f.get('id','')); lon,lat=f['geometry']['coordinates'][:2]; name=str(t.get('name') or '').strip(); state=t.get('addr:state',''); key=(name.casefold(),round(lat,5),round(lon,5))
        reason='conflicting state tag' if state and state.casefold()!='andhra pradesh' else 'duplicate ID or named coordinate' if oid in ids or (name and key in seen) else ''
        if reason: excluded.append(dict(osm_id=oid,name=name,reason=reason));continue
        ids.add(oid);seen.add(key)
        hospitals.append(dict(hospital_id=len(hospitals)+1,osm_id=oid,name=name or f'Unnamed facility {oid}',latitude=lat,longitude=lon,district=t.get('addr:district','Unknown'),address=t.get('addr:full',''),source='OpenStreetMap',verification='unverified',name_missing=int(not name)))
    write(a.out/'hospitals.csv',list(hospitals[0]),hospitals);write(a.out/'excluded.csv',['osm_id','name','reason'],excluded)
    resources=[]
    for h in hospitals:
        beds=rng.randint(5,80);icu=rng.randint(0,15);resources.append(dict(hospital_id=h['hospital_id'],total_beds=beds,available_beds=rng.randint(0,beds),icu_total=icu,icu_available=rng.randint(0,icu),simulation=True))
    write(a.out/'hospital_resources.csv',list(resources[0]),resources)
    ambulances=[]
    # At mapped facilities, not random off-road coordinates; no actual fleet claims.
    for i,h in enumerate(rng.sample(hospitals,min(500,len(hospitals))),1):
        kind=rng.choice(['BLS','ALS']);ambulances.append(dict(ambulance_id=f'AMB{i:04}',hospital_id=h['hospital_id'],latitude=h['latitude'],longitude=h['longitude'],type=kind,equipment='oxygen;first_aid' if kind=='BLS' else 'oxygen;first_aid;monitor;ventilator',status=rng.choices(['available','busy','offline'],[75,20,5])[0],simulation=True))
    write(a.out/'ambulances.csv',list(ambulances[0]),ambulances)
    categories=['cardiac','respiratory','trauma','neurological','other']; emergency=[]; start=datetime(2026,1,1)
    for i in range(10000):
        h=rng.choice(hospitals); cat=rng.choice(categories);emergency.append(dict(emergency_id=i+1,timestamp=(start+timedelta(minutes=rng.randrange(90*1440))).isoformat(),latitude=h['latitude'],longitude=h['longitude'],scenario_category=cat,description=f'Synthetic {cat} scenario',simulation=True))
    emergency.sort(key=lambda r:r['timestamp']);write(a.out/'emergency_history.csv',list(emergency[0]),emergency)
    selected=resources if a.history_hospitals==0 else rng.sample(resources,min(a.history_hospitals,len(resources)))
    def history():
        for h in selected:
            total=h['total_beds'];occ=total-h['available_beds']
            for hour in range(90*24):
                arrivals=min(total-occ,rng.choices([0,1,2,3],[5,4,2,1] if 8<=hour%24<=20 else [12,3,1,1])[0]);discharges=min(occ,rng.choices([0,1,2,3],[6,4,2,1])[0]);occ+=arrivals-discharges
                yield dict(hospital_id=h['hospital_id'],timestamp=(start+timedelta(hours=hour)).isoformat(),total_beds=total,arrivals=arrivals,discharges=discharges,available_beds=total-occ,simulation=True)
    write(a.out/'hospital_history.csv.gz',['hospital_id','timestamp','total_beds','arrivals','discharges','available_beds','simulation'],history())
    summary=dict(input_features=len(features),retained=len(hospitals),excluded=len(excluded),ambulances=len(ambulances),emergencies=len(emergency),history_hospitals=len(selected),history_rows=len(selected)*2160);(a.out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':main()
