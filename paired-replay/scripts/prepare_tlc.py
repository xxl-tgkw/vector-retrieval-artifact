"""Frozen recent operational event records; no simulated production ANN requests."""
import hashlib,json,struct,zipfile,os
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from shapely.geometry import Polygon

ROOT=Path(__file__).resolve().parents[1]
SOURCE_DIR=Path(os.environ.get('TLC_SOURCE_DIR','/dev/shm'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def zones():
    archive=SOURCE_DIR/'uvr-20261214-taxi_zones.zip'
    with zipfile.ZipFile(archive) as z:
        dbf=z.read('taxi_zones/taxi_zones.dbf');shape=z.read('taxi_zones/taxi_zones.shp')
    n=struct.unpack('<I',dbf[4:8])[0];header,record=struct.unpack('<HH',dbf[8:12]);fields=[]
    for i in range(32,header-1,32):
        f=dbf[i:i+32];fields.append((f[:11].split(b'\0')[0].decode(),f[16]))
    rows=[]
    for i in range(n):
        b=dbf[header+i*record:header+(i+1)*record];pos=1;r={}
        for name,length in fields:r[name]=b[pos:pos+length].decode('latin1').strip();pos+=length
        rows.append(r)
    centers=np.full((266,2),np.nan);names={};pos=100;i=0
    while pos<len(shape):
        size=struct.unpack('>i',shape[pos+4:pos+8])[0]*2;data=shape[pos+8:pos+8+size];pos+=8+size
        kind=struct.unpack('<i',data[:4])[0]
        assert kind==5,kind
        parts,points=struct.unpack('<ii',data[36:44])
        offsets=np.frombuffer(data,dtype='<i4',count=parts,offset=44)
        xy=np.frombuffer(data,dtype='<f8',count=points*2,offset=44+4*parts).reshape(-1,2)
        rings=[xy[a:b] for a,b in zip(offsets,np.r_[offsets[1:],points])]
        polygons=[Polygon(r) for r in rings if len(r)>=4]
        polygon=max(polygons,key=lambda p:p.area)
        center=polygon.centroid;zone=int(rows[i]['LocationID'])
        centers[zone]=[center.x,center.y];names[str(zone)]=rows[i]['zone'];i+=1
    # NAD83 Long Island US feet -> centered kilometers; no guessed latitude.
    reference=np.nanmean(centers,axis=0);centers=(centers-reference)*0.304800609601219/1000
    meta=dict(source='https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip',sha256=sha(archive),
        coordinate_system='NAD83 New York Long Island US survey feet',conversion_to_km=0.304800609601219/1000,
        reference_usfeet=reference.tolist(),names=names)
    return centers,meta

def main():
    out=ROOT/'data';out.mkdir(exist_ok=True)
    center,zone_meta=zones();all_rows=[];sources=[];counts=[]
    np.savez_compressed(out/'zone-catalog.npz',xy_km=center.astype('float32'))
    columns=['tpep_pickup_datetime','tpep_dropoff_datetime','PULocationID','DOLocationID','trip_distance']
    for month in ['2025-01','2025-02']:
        p=SOURCE_DIR/f'uvr-tlc-{month}.parquet';file=pq.ParquetFile(p)
        start=np.datetime64(month+'-01','us').astype('int64')
        end=np.datetime64('2025-02-01' if month=='2025-01' else '2025-03-01','us').astype('int64')
        count=0;offset=0
        for batch in file.iter_batches(batch_size=200000,columns=columns):
            t=batch.column(0).to_numpy(zero_copy_only=False).astype('datetime64[us]').astype('int64')
            u=batch.column(1).to_numpy(zero_copy_only=False).astype('datetime64[us]').astype('int64')
            pu=batch.column(2).to_numpy(zero_copy_only=False).astype('int64')
            do=batch.column(3).to_numpy(zero_copy_only=False).astype('int64')
            miles=batch.column(4).to_numpy(zero_copy_only=False).astype('float64')
            ids=np.arange(offset,offset+len(t),dtype='uint64')+(0 if month=='2025-01' else 1<<32);offset+=len(t)
            good=(t>=start)&(t<end)&(u>=t)&(u-t>=60000000)&(u-t<=7200000000)&(miles>0)&(miles<=100)&(pu>0)&(pu<264)&(do>0)&(do<264)
            good &= np.isfinite(center[np.clip(pu,0,265)]).all(1)&np.isfinite(center[np.clip(do,0,265)]).all(1)
            count+=int(good.sum())
            # Keep compact typed columns and all eligible identities until sampling.
            all_rows.append((t[good]//1000000,u[good]//1000000,pu[good].astype('int16'),do[good].astype('int16'),miles[good].astype('float32'),ids[good]))
        counts.append(dict(month=month,source_rows=file.metadata.num_rows,eligible_rows=count))
        sources.append(dict(url=f'https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{month}.parquet',
            bytes=p.stat().st_size,sha256=sha(p)))
        print(month,'read',file.metadata.num_rows,'eligible',count,flush=True)
    pickup,completion,pu,do,miles,source_ids=[np.concatenate([r[j] for r in all_rows]) for j in range(6)]
    del all_rows
    # Stable deterministic source-ID hash selects disjoint corpus and held-out roles.
    key=source_ids.copy();key=(key^(key>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
    key=(key^(key>>np.uint64(27)))*np.uint64(0x94d049bb133111eb);key^=key>>np.uint64(31)
    corpus=np.flatnonzero(key%np.uint64(10)!=0)
    rng=np.random.default_rng(20261214);corpus=rng.choice(corpus,1000000,replace=False)
    corpus=corpus[np.lexsort((source_ids[corpus],completion[corpus]))]
    query=np.flatnonzero(key%np.uint64(10)==0)
    # Freeze a large held-out pool spanning the observed source period.
    query=rng.choice(query,20000,replace=False);query=query[np.lexsort((source_ids[query],completion[query]))]
    def vectors(ii):
        p=center[pu[ii]];d=center[do[ii]]
        seconds=(pickup[ii]%86400)/86400*2*np.pi
        week=(pickup[ii]//86400%7)/7*2*np.pi
        return np.ascontiguousarray(np.c_[p/20,d/20,(d-p)/20,
            np.log1p((completion[ii]-pickup[ii])/60)/4,np.log1p(miles[ii])/3,
            np.sin(seconds),np.cos(seconds),np.sin(week),np.cos(week)],dtype='float32')
    # Zipped storage avoids retaining the full parquet sources.
    dest=out/'tlc2025.npz'
    np.savez_compressed(dest,vectors=vectors(corpus),queries=vectors(query),
        source_ids=source_ids[corpus],query_source_ids=source_ids[query],
        pickup_xy_km=center[pu[corpus]].astype('float32'),query_pickup_xy_km=center[pu[query]].astype('float32'),
        completion_s=completion[corpus],query_completion_s=completion[query],
        pickup_s=pickup[corpus],query_pickup_s=pickup[query],
        pickup_zone=pu[corpus],query_pickup_zone=pu[query],
        dropoff_zone=do[corpus],query_dropoff_zone=do[query])
    assert not set(source_ids[corpus])&set(source_ids[query])
    manifest=dict(dataset='NYC TLC yellow taxi 2025 January--February',sources=sources,source_counts=counts,
        corpus=1000000,query_pool=20000,dimension=12,fixture_sha256=sha(dest),
        vector_definition='pickup/dropoff/displacement centered km /20; log1p(duration minutes)/4; log1p(miles)/3; sine/cosine hour/day-of-week',
        chronology='reported local pickup/dropoff timestamps, ordered by completed-trip time and stable source-row ID',
        query_roles='stable source-ID hash holdout, disjoint from corpus; panels drawn from completed records available at each checkpoint',
        spatial_predicate='squared pickup-zone centroid distance <= radius_km^2; query and exact oracle apply the identical predicate',
        temporal_semantics='completion time for availability; seven-day event-time retention in observed-order expiration replay',
        zone_metadata=zone_meta,
        source_limits='Operational trip-record event trace, not ingestion timestamps or production ANN query traffic; zone centroids are coarse spatial proxies.')
    (out/'tlc2025-manifest.json').write_text(json.dumps(manifest,indent=2));print('FIXTURE',dest.stat().st_size,flush=True)

if __name__=='__main__':main()
