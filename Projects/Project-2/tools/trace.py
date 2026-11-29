import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench, numpy as np, inspect
from env import Game, load_params
names=[bench.folder(d) for d in sys.argv[1:]]
mods=[bench.load(n) for n in names]
p=load_params(); g=Game(len(names),p); conf=bench.Struct(p)
while not g.done:
    obs=g.observation(); acts=[]
    for i,m in enumerate(mods):
        o=bench.Struct(obs); o['agentIndex']=i; acts.append(m.agent(o,conf,bench.Action()))
    if g.turn<8 or g.turn%10==0 or g.turn>93:
        print(g.turn,'x',np.round(g.x,3),'m',np.round(g.m,2),'d',np.round(np.minimum(acts,g.budgets()),3))
    g.step(acts)
print(names, np.round(g.scores,2))
