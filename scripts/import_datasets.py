"""Import into original starter schema; run from project root with python -m scripts.import_datasets."""
import csv
from pathlib import Path
from sqlalchemy import select
from sqlalchemy.orm import Session
from backend.app.main import Base,engine,Hospital,Ambulance

def rows(name):
    with open(Path('data')/name,encoding='utf-8',newline='') as f:return list(csv.DictReader(f))

def main():
    resources={r['hospital_id']:r for r in rows('hospital_resources.csv')}; mapping=[]
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        existing={r.name:r for r in s.scalars(select(Hospital))}; fleet={r.name:r for r in s.scalars(select(Ambulance))}
        for h in rows('hospitals.csv'):
            prefix=f"[SIM OSM {h['osm_id']}] ";name=(prefix+h['name'])[:200];r=existing.get(name)
            if r is None:
                r=Hospital(name=name,latitude=float(h['latitude']),longitude=float(h['longitude']),available_beds=int(resources[h['hospital_id']]['available_beds']));s.add(r);s.flush();existing[name]=r
            mapping.append({'hospital_id':h['hospital_id'],'db_id':r.id})
        for a in rows('ambulances.csv'):
            name='SIM '+a['ambulance_id']
            if name not in fleet:
                r=Ambulance(name=name,latitude=float(a['latitude']),longitude=float(a['longitude']),status=a['status']);s.add(r);fleet[name]=r
        s.commit()
    with open('data/hospital_db_mapping.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['hospital_id','db_id']);w.writeheader();w.writerows(mapping)
    print('Import complete; existing rows preserved. Only starter schema fields imported.')
if __name__=='__main__':main()
