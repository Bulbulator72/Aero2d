"""Experimental shared-memory restricted additive Schwarz for the global RANS GMRES.
Local ILU only; the true global Jacobian–vector product keeps all interfaces coupled.
"""
from concurrent.futures import ThreadPoolExecutor, wait
import numpy as np
from .bilu import NativeBlockILU

def partition(xy, count):
    def split(ids,k):
        if k==1:return [ids]
        xy0=xy[ids]
        axis=int(np.argmax(np.ptp(xy0,axis=0)))
        left=k//2
        order=np.argsort(xy0[:,axis],kind='stable')
        at=len(ids)*left//k
        return split(ids[order[:at]],left)+split(ids[order[at:]],k-left)
    return split(np.arange(len(xy)),count)

class DomainILU:
    native=True
    checked_inverse=True
    def __init__(self,xy,r,c,k,fill,parts,overlap=1):
        self.n=len(xy); self.k=k
        if not (2 <= parts <= self.n and overlap in (0,1)):
            raise ValueError("Invalid domain count or overlap")
        self.pieces=[]
        cores=partition(xy,parts)
        for core in cores:
            mask=np.zeros(self.n,bool); mask[core]=True
            if overlap:
                mask[c[mask[r]]] = True
            ids=np.flatnonzero(mask)
            local=np.full(self.n,-1,np.int64); local[ids]=np.arange(len(ids))
            keep=np.flatnonzero(mask[r]&mask[c])
            ilu=NativeBlockILU(len(ids),local[r[keep]],local[c[keep]],k=k,fill=fill,threads=1)
            self.pieces.append((core,ids,local[core],keep,ilu))
        assert np.array_equal(np.sort(np.concatenate(cores)),np.arange(self.n))
        self.pool=ThreadPoolExecutor(max_workers=parts)
    def _run(self,fn):
        fut=[self.pool.submit(fn,p) for p in self.pieces]
        wait(fut)
        return [f.result() for f in fut]
    def factor(self,blocks):
        def task(piece):
            *_,keep,i=piece
            i.factor(blocks[keep])
            if not np.isfinite(i.invU).all():raise np.linalg.LinAlgError("Invalid local ILU")
        self._run(task)
        return self
    def solve(self,rhs):
        b=np.asarray(rhs).reshape(self.n,self.k)
        out=np.empty_like(b)
        def task(piece):
            core,ids,local_core,_,i=piece
            y=i.solve(b[ids]).reshape(-1,self.k)
            out[core]=y[local_core]
        self._run(task)
        return out.ravel()
    def close(self):
        self.pool.shutdown(wait=True)
