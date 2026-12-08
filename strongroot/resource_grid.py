"""Maintain certified caps on the finite resource domain through the native resource grid."""
import ctypes as C
from pathlib import Path
from weakref import finalize
from graph_model import GRID_ROW_LIMIT, NativeRangeError, check_grid

lib=C.CDLL(str(Path(__file__).with_name('resource_grid_kernel.so')))
I=C.c_int64; J=C.c_int; V=C.c_void_p; P=C.POINTER(I)
for name,ret,args in [
    ('grid_new',V,[I,I,I]), ('grid_free',None,[V]), ('grid_floor',None,[V,I]),
    ('grid_row',J,[V,I,I,I,I,I,I]), ('grid_peak',None,[V,P]),
]:
    f=getattr(lib,name);f.restype=ret;f.argtypes=args


class Grid:
    def __init__(self,q,h,target):
        check_grid(q,h)
        self._check_floor(target)
        self.ptr=lib.grid_new(q,h,target)
        if not self.ptr:raise MemoryError('resource domain allocation failed')
        self.release=finalize(self,lib.grid_free,self.ptr)

    @staticmethod
    def _check_floor(value):
        if type(value) is not int or not 0 <= value < 2**63-1:
            raise NativeRangeError('resource grid cutoff exceeds signed 64-bit range')

    def floor(self,value):
        self._check_floor(value)
        lib.grid_floor(self.ptr,value)

    def apply(self,row):
        n,d,a,b,w,total=row
        if (any(type(x) is not int or abs(x)>=GRID_ROW_LIMIT for x in row)
                or n<=0 or d<=0 or w<0):
            raise NativeRangeError('row exceeds the exact grid arithmetic range')
        if not lib.grid_row(self.ptr,*row):
            raise NativeRangeError('native resource grid rejected the row')

    def peak(self):
        out=(I*4)();lib.grid_peak(self.ptr,out);return tuple(out)


class ResourceMaster:
    def __init__(self,g,lower):
        self.g=g;self.s=sum(g['supply']);self.h=sum(g['population'])
        self.grid=Grid(self.s,self.h,lower)
        self.lines={};self.last=(self.s,self.h)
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
