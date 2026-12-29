"""Representative warmed-up single training step: tensor allocation high-water increment."""
import experiment14 as e
import csv
T=e.torch
x,y,*_=e.v.data(611,'entangled');x=x[:64];y=y[:64]
rows=[]
for label in ['rms6','adam12','adamw12','sgd100','adafactor30','tangent12','factrms12','scn6','full_rms6','full_adam12']:
 m=e.make(label,611);opt=e.optimizer(m,label)
 def step():
  opt.zero_grad(set_to_none=True);loss=e.old.nll(m(x),y);loss.backward()
  if label.startswith(('left','tangent')):e.precondition(m,label)
  opt.step()
 for _ in range(4):step()
 opt.zero_grad(set_to_none=True)
 with T.profiler.profile(activities=[T.profiler.ProfilerActivity.CPU],profile_memory=True) as p:step()
 live=peak=0
 for ev in sorted(p.events(),key=lambda z:z.time_range.start):
  live+=ev.self_cpu_memory_usage;peak=max(peak,live)
 rows.append(dict(model=label,optimizer_state_bytes=e.state_bytes(opt),peak_extra_step_tensor_bytes=peak,params=sum(z.numel() for z in m.parameters())))
with open('training_memory.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(rows)
