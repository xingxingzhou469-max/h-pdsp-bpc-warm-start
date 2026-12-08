"""Reliability branching on binary station and original-arc incidence."""
from collections import defaultdict


class Reliability:
    observations_required = 2
    probe_candidates = 2

    def __init__(self):
        self.samples = defaultdict(lambda: [[0.,0],[0.,0]])
        self.total = [[0.,0],[0.,0]]
        self.reliable = 0

    def ready(self,event):
        return all(n>=self.observations_required for _,n in self.samples[event])

    def update(self,event,present,fraction,gain):
        distance = 1-fraction if present else fraction
        value = max(0.,gain)/distance
        for sample in (self.samples[event][present],self.total[present]):
            sample[0] += value
            sample[1] += 1

    def rank(self,event,fraction):
        drops = []
        for local,prior,distance in zip(self.samples[event],self.total,(fraction,1-fraction),strict=True):
            total,n = local if local[1] else prior
            drops.append(distance*(total/n if n else 1.))
        return min(drops)+.1*max(drops)
