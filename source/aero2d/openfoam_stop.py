"""Graceful OpenFOAM stop for UI requests or a residual criterion."""
import math
import os
import re
import subprocess
import tempfile
import time

from collections import deque

from .openfoam_monitor import FIELDS, LogResiduals, ForceTrace


def validate_stop(threshold, hold, cl_range=None, cd_range=None):
    if not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("Порог невязки: число между 0 и 1, например 1e-4.")
    if type(hold) is not int or not 1 <= hold <= 10000:
        raise ValueError("Итераций подряд: целое от 1 до 10 000.")
    if cl_range is None and cd_range is None:
        return threshold,hold
    if not all(x is not None and math.isfinite(x) and 0 < x <= 1 for x in (cl_range,cd_range)):
        raise ValueError("Размахи Cl и Cd: положительные абсолютные допуски не больше 1.")
    if hold<2:
        raise ValueError("Для контроля сил нужны хотя бы две итерации подряд.")
    return threshold,hold,cl_range,cd_range


def _atomic(path, content):
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,prefix=".aero2d-",
                                     encoding="utf-8",delete=False) as out:
        tmp=type(path)(out.name)
        out.write(content)
    try:
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


class _SlidingRange:
    def __init__(self):
        self.low,self.high=deque(),deque()

    def clear(self):
        self.low.clear()
        self.high.clear()

    def advance(self,step,val,hold):
        while self.low and (self.low[-1][1]>=val):
            self.low.pop()
        while self.high and (self.high[-1][1]<=val):
            self.high.pop()
        self.low.append((step,val))
        self.high.append((step,val))
        while self.low[0][0]<=step-hold:
            self.low.popleft()
        while self.high[0][0]<=step-hold:
            self.high.popleft()
        return self.high[0][1]-self.low[0][1]


class ResidualStop:
    def __init__(self, case, solver, threshold=None, hold=None, cl_range=None, cd_range=None, *, manual_stop=None, fields=FIELDS):
        opts=validate_stop(threshold,hold,cl_range,cd_range) if threshold is not None else (None,None)
        self.threshold,self.hold,*force=opts
        self.force_limits=tuple(force)
        self.force=ForceTrace(case) if force else None
        self.ranges=tuple(_SlidingRange() for _ in force)
        self.force_at_hit=None
        self.manual_stop=manual_stop
        self.log=LogResiduals(case/("log."+solver))
        self.log.fields=fields
        self.control=case/"system/controlDict"
        self.hit=None
        self.requested=False
        self._scanned=0
        self._streak=0
        self._prior=None

    @property
    def manual(self):
        return self.manual_stop is not None and self.manual_stop.is_set()

    @property
    def wants_end(self):
        return self.hit is not None or self.manual

    def poll(self, final=False):
        if self.threshold is None and not self.manual:
            return
        self.log.refresh(final=final)
        if self.threshold is None or self.hit is not None:
            return
        if self.force is not None:
            self.force.read(final=final)
        for step in self.log.completed[self._scanned:]:
            if self.force is not None and not final and step>self.force.latest:
                break  # coefficient output can lag behind the solver log
            self._scanned+=1
            row=self.log.rows.get(step,{})
            coeff=self.force.rows.get(step) if self.force is not None else ()
            consecutive=self._prior is None or step==self._prior+1
            acceptable=all(k in row and 0<=row[k]<=self.threshold for k in self.log.fields) and coeff is not None
            if not consecutive or not acceptable:
                self._streak=0
                for span in self.ranges:
                    span.clear()
            self._prior=step
            if not acceptable:
                continue
            self._streak+=1
            spans=tuple(r.advance(step,v,self.hold) for r,v in zip(self.ranges,coeff))
            if self._streak>=self.hold and all(v<=cap for v,cap in zip(spans,self.force_limits)):
                self.hit=step
                self.force_at_hit=spans or None
                break

    def run(self, argv, stream, timeout, opts):
        old=self.control.read_text(encoding="utf-8")
        live,n=re.subn(r"\brunTimeModifiable\s+(true|false)\s*;","runTimeModifiable true;",old,count=1)
        if n!=1 or not re.search(r"\bstopAt\s+endTime\s*;",live):
            raise ValueError("Штатная остановка требует проекта OpenFOAM из Aero2D.")
        if live!=old:
            _atomic(self.control,live)
        deadline=time.monotonic()+timeout
        try:
            with subprocess.Popen(argv,stdout=stream,stderr=subprocess.STDOUT,**opts) as proc:
                try:
                    while proc.poll() is None:
                        self.poll()
                        if (self.wants_end and self.log.completed and not self.requested
                                and int(time.time())>int(self.control.stat().st_mtime)):
                            _atomic(self.control,re.sub(r"\bstopAt\s+endTime\s*;",
                                                        "stopAt writeNow;",live,count=1))
                            self.requested=True
                        if time.monotonic()>=deadline:
                            raise subprocess.TimeoutExpired(argv,timeout)
                        try:
                            proc.wait(timeout=.15)
                        except subprocess.TimeoutExpired:
                            pass
                except BaseException:
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait()
                    raise
                self.poll(final=True)
                return subprocess.CompletedProcess(argv,proc.returncode)
        finally:
            if live!=old or self.requested:
                _atomic(self.control,old)
