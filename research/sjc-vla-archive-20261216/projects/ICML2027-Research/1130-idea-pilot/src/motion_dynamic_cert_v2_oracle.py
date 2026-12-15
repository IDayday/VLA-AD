"""Private v2 Shapely service: one queried outcome at a time. Full matrix only after trace lock."""

from functools import lru_cache
from hashlib import sha256
import numpy as np

from motion_dynamic_cert_io import OLD,OUT,TIMES,read,load,arrays,write,digest
from motion_dynamic_cert_oracle import targets,polygon_row,upstream

V2=OUT/"v2"


class PrivateOracle:
    def __init__(self):
        seal=read(V2/"method-lock.json")
        for name,h in seal["sources_sha256"].items():
            from pathlib import Path
            assert digest(Path(name))==h
        self.input=load(OUT/"public-paths.npz")
        self.geometry={r["id"]:r for r in read(OLD/"true-geometry-audit.json")["rows"]}
        self.a=[]
        for ident in self.input["id"]:
            values=[3*((int.from_bytes(sha256(("dynamic-cert-v2/"+k+"/"+ident).encode()).digest()[:8],"big")+.5)/2**64)-1.5
                    for k in ("a","b")]
            self.a.append(((values[0],values[0]),tuple(values)))

    @lru_cache(maxsize=120)
    def ego(self,i,j):
        return polygon_row(self.input["paths"][i,j],1.6,3.)

    @lru_cache(maxsize=48)
    def actor(self,i,r,w):
        g=self.geometry[self.input["id"][i]]
        tr=targets(g,self.input["speeds"][i,w],self.a[i][r][w])
        return polygon_row(tr,g["width_m"],g["length_m"])

    @lru_cache(maxsize=4096)
    def answer(self,i,r,w,j):
        if j<0 or j>=7 or w not in (0,1):raise ValueError("Out-of-scope physical call")
        return 1 if upstream().shapely.intersects(self.ego(i,j),self.actor(i,r,w)).any() else -1


def complete():
    seal=read(V2/"query-lock.json")
    if digest(V2/"query-traces.json")!=seal["traces_sha256"]:raise ValueError("Unsealed traces")
    service=PrivateOracle()
    y=np.array([[[[service.answer(i,r,w,j) for j in range(7)] for w in range(2)] for r in range(2)]
               for i in range(len(service.input["id"]))],dtype=np.int8)
    arrays(V2/"private-verification.npz",id=service.input["id"],truth=y,real_acceleration=np.asarray(service.a))
    write(V2/"verification-release.json",{"query_lock_sha256":digest(V2/"query-lock.json"),
         "full_truth_sha256":digest(V2/"private-verification.npz"),"calls":y.size})


if __name__=="__main__":complete()
