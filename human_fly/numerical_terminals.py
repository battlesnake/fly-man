"""Explicit, bounded absorbing failures; infrastructure errors still abort."""

PHYSICAL_REASONS=frozenset({'nonfinite_qpos','nonfinite_qvel','nonfinite_qacc',
                          'nonfinite_act','excessive_speed'})


class NumericalTerminals:
    def __init__(self,mode='abort',limit=3,count=0):
        if mode not in ('abort','terminal') or not 1<=limit<=3 or not 0<=count<=limit:
            raise ValueError('Invalid numerical terminal policy or restored count')
        self.mode,self.limit,self.count=mode,limit,count

    def accept(self,failures):
        if not failures:return set()
        eligible=all(reasons and set(reasons)<=PHYSICAL_REASONS for reasons in failures.values())
        if self.mode!='terminal' or not eligible or self.count+len(failures)>self.limit:
            raise RuntimeError('Invalid batched transition: '+str(failures)+
                f'; numerical terminals {self.count}/{self.limit}, mode={self.mode}')
        self.count+=len(failures)
        return set(failures)
