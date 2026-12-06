"""Maintain certified caps on the finite resource domain and extract a small proof."""
import ctypes as C
from pathlib import Path
from weakref import finalize
from copy import deepcopy

lib=C.CDLL(str(Path(__file__).with_name('resource_grid_kernel.so')))
I=C.c_int64; J=C.c_int; V=C.c_void_p; P=C.POINTER(I)
for name,ret,args in [('grid_new',V,[J,J,I]),('grid_free',None,[V]),('grid_floor',None,[V,I]),
                      ('grid_row',None,[V,I,I,I,I,I,I]),('grid_box',None,[V,J,J,J,J,I]),
                      ('grid_peak',None,[V,P]),('grid_hull',None,[V,J,J,I,P])]:
    f=getattr(lib,name);f.restype=ret;f.argtypes=args


class Grid:
    def __init__(self,q,h,target):
        self.q,self.h=q,h
        self.ptr=lib.grid_new(q,h,target)
        if not self.ptr:raise MemoryError('resource domain allocation failed')
        self.release=finalize(self,lib.grid_free,self.ptr)
    def floor(self,value):lib.grid_floor(self.ptr,value)
    def apply(self,row):
        if max(map(abs,row))>=2**48 or max(abs(row[2])*self.q,abs(row[3])*self.h)>=2**86:
            raise ValueError('row exceeds the exact grid arithmetic range')
        lib.grid_row(self.ptr,*row)
    def box(self,box,cap):lib.grid_box(self.ptr,*box,cap)
    def peak(self):
        out=(I*4)();lib.grid_peak(self.ptr,out);return tuple(out)
    def hull(self,lo,hi,goal):
        out=(I*5)();lib.grid_hull(self.ptr,lo,hi,goal,out);return tuple(out)


def cap_at(row,q,h):
    n,d,a,b,w,total=row
    rem=total-a*q-b*h
    if rem<0:return 0
    if w:return min(q*h,(rem//w)*max(n*h,d*q)//(n*d))
    return q*h


class ResourceMaster:
    def __init__(self,g,lower):
        self.g=g;self.s=sum(g['supply']);self.h=sum(g['population'])
        self.grid=Grid(self.s,self.h,lower)
        self.lines={};self.patches=[];self.last=(self.s,self.h)
    def add_linear(self,a,b,total,proof):
        nums=(1,1,a,b,0,total)
        if nums not in self.lines:
            self.grid.apply(nums);self.lines[nums]=dict(a=a,b=b,total=total,proof=proof)
    def add(self,quote):
        if 'row' not in quote:return
        line=tuple(quote['row'])+(quote['total'],)
        if line not in self.lines:
            self.grid.apply(line)
            self.lines[line]={k:quote[k] for k in ('row','pi','B','total','oracle','triples') if k in quote}
    def patch(self,doc):
        cap=doc['energy_bound'];box=doc['box']
        if cap>=box[1]*box[3]:return
        self.grid.box(box,cap)
        self.patches.append(deepcopy(doc))
    def proof(self,value):
        # Manufacture the certificate from scratch at this cutoff. Every point
        # which can exceed it must be explicitly covered by an included row or box.
        src=Grid(self.s,self.h,value)
        patches=[]
        keep={}
        while True:
            peak,q,h,count=src.peak()
            if peak<=value:break
            line=min(self.lines,key=lambda r:cap_at(r,q,h),default=None)
            if line is not None and cap_at(line,q,h)<=value:
                keep[line]=self.lines[line];src.apply(line);continue
            choices=[p for p in self.patches if p['energy_bound']<=value and
                     p['box'][0]<=q<=p['box'][1] and p['box'][2]<=h<=p['box'][3]]
            if not choices:raise ArithmeticError('open resource point in proof extraction')
            p=max(choices,key=lambda p:(p['box'][1]-p['box'][0]+1)*(p['box'][3]-p['box'][2]+1))
            patches.append(p);src.box(p['box'],p['energy_bound'])
        src.release()
        for box in patches:
            for raw in box.get('supports',[]):
                key=tuple(raw)
                if key in self.lines:keep[key]=self.lines[key]
        return dict(kind='shape',upper=value,target=value,
                    linear_rows=[d for r,d in keep.items() if r[4]==0],
                    rows=[d for r,d in keep.items() if r[4]],
                    patches=patches,tree=dict(box=[0,self.s,0,self.h],upper=value))
