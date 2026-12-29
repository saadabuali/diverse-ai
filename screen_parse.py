from pathlib import Path
import pandas as pd
p=Path(__file__).parent; rows=[]
for f in sorted(p.glob('screen_*.log')):
    for l in f.read_text().splitlines():
        z=l.split()
        if len(z)==7 and z[0] in ['factorial','entangled','interaction']:
            rows.append([z[0],int(z[1]),z[2],int(z[3]),int(z[4]),float(z[5]),float(z[6])])
x=pd.DataFrame(rows,columns=['task','seed','model','params','steps','budget8_coverage_rounded','fixed_coverage_rounded']);assert len(x)==81 and not x.duplicated(['task','seed','model']).any();x.to_csv(p/'screen_results_from_logs.csv',index=False)
print(x.groupby('model').budget8_coverage_rounded.mean().sort_values(ascending=False))
