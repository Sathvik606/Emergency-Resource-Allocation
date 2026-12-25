import httpx
base='http://127.0.0.1:8000'
for name,lat,lon in [('Visakhapatnam',17.6868,83.2185),('Vijayawada',16.5062,80.648),('Tirupati',13.6288,79.4192),('Kurnool',15.8281,78.0373),('Anantapur',14.6819,77.6006),('Bhimavaram',16.5449,81.5212)]:
    for path,data in [('hospitals',{'name':f'DEMO Hospital {name}','available_beds':5}),('ambulances',{'name':f'DEMO Ambulance {name}'})]:
        r=httpx.post(f'{base}/{path}',json=data|{'latitude':lat,'longitude':lon}); r.raise_for_status()
print('Added 12 fictional resources. Run only once per empty database.')
