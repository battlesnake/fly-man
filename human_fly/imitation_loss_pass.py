"""Resumable deterministic loss-pass accounting, bound to one frozen model."""
import copy
import hashlib
import json

class LossPass:
    def __init__(self, rows, model_sha256, saved=None):
        self.identity=dict(model_sha256=model_sha256, rows_sha256=hashlib.sha256(
            json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest())
        if not model_sha256 or not rows: raise ValueError('Require fixed model and rows')
        self.rows=rows; self.cursor=0; self.sums={}
        if saved is not None:
            if saved['identity']!=self.identity: raise ValueError('Diagnostic model or partition changed')
            self.cursor=saved['cursor']; self.sums=copy.deepcopy(saved['sums'])
            if not isinstance(self.cursor,int) or not 0<=self.cursor<=len(rows): raise ValueError('Invalid cursor')
            expected=sum(r['rows'] for r in rows[:self.cursor])
            if self.sums.get('all',[0,0,0])[2]!=expected: raise ValueError('Partial diagnostic count mismatch')

    def add(self, start, block, result):
        if start!=self.cursor or block!=self.rows[start:start+len(block)] or not block:
            raise ValueError('Duplicate, missing or changed diagnostic episodes')
        expected=sum(r['rows'] for r in block)
        if result['rows']!=expected or result['episodes']!=len(block) or result['metrics']['all']['rows']!=expected:
            raise ValueError('Incomplete diagnostic block')
        for key,value in result['metrics'].items():
            count=value['rows']
            totals=self.sums.setdefault(key,[0.,0.,0])
            totals[0]+=value['action_mse']*count
            totals[1]+=value['excitation_mse']*count
            totals[2]+=count
        self.cursor+=len(block)

    def snapshot(self):
        return copy.deepcopy(dict(identity=self.identity,cursor=self.cursor,sums=self.sums))

    def report(self):
        return dict(complete=self.cursor==len(self.rows),episodes=self.cursor,
                    rows=self.sums.get('all',[0,0,0])[2],identity=self.identity,
                    metrics={k:dict(action_mse=v[0]/v[2],excitation_mse=v[1]/v[2],
                                     loss=(v[0]+v[1])/v[2],rows=v[2]) for k,v in self.sums.items()})
