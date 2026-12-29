import experiment15 as n,screen_original as o,itertools,torch
for perm in itertools.permutations(range(4)): assert perm[3]==perm[0]^perm[1]^perm[2]
o.Joint=n.Joint
for task in n.TASKS:
 x,y,xt,t,_=n.data(700,task)
 for k in ('dense_rms','pair_static_rms','pair_input_rms'):
  m=n.make(k,700);n.train(m,x,y,700,k,10)
  dk='pair' if k=='dense_rms' else 'joint'
  for a in (32,256):
   v=n.decode(m,xt,t,dk,attempts=a);w=o.decode(m,xt,t,dk,attempts=a)
   for key in ('cov','unique','accuracy','attempts'):assert v[key]==w[key],(task,k,a,v,w)
print('All 24 local permutations and 30 paired candidate-metric checks passed.')
for g,k in [(2,'pair_static_rms'),(3,'triple_static_rms')]:
 m=n.make(k,700);x,y,_,_,_=n.data(700,'factorial');z=m.out(m.enc(x[:64])).reshape(-1,8,12);a=n.old.nll(z,y[:64]);b=m.loss(x[:64],y[:64]);print(k,'zero coupling loss error',abs(float((a-b).detach())))
 assert torch.allclose(a,b,atol=1e-6)
