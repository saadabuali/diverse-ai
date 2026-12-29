#!/usr/bin/env python3
"""Recalculate publication metrics from archived records, not from chat summaries."""
from pathlib import Path
import hashlib, json, ast, re
import pandas as pd
import numpy as np
from scipy.stats import t

ROOT=Path(__file__).resolve().parents[1]
E=ROOT/'experiments'; R=ROOT/'results'
# Main tables only. These counts are evaluation rows, not independent training runs.
SPEC=[
 ('floating_phase_results.csv',50,'seed kind'),('fpn_v02_results.csv',170,'seed kind regime lam'),('fpn_v03_results.csv',180,'seed kind impl regime'),
 ('fpn_v04_results.csv',3360,'seed d problem method'),('fpn_v05_results.csv',3840,'seed d problem method'),('fpn_v06_results.csv',5760,'seed d problem method'),('rsn_v07_results.csv',4800,'seed d problem method'),
 ('scn_v08_results.csv',120,'task seed regime model'),('scn_v09_results.csv',280,'task seed regime model'),('scn_v10_results.csv',560,'task seed regime model'),
 ('validation_results.csv',270,'task seed model'),('validation_results.csv',1440,'task seed model decoder'),('val_results.csv',840,'task seed model decoder'),('validation.csv',400,'task seed model'),('val_results.csv',610,'task seed model decoder'),('validation.csv',360,'task seed model')]

def audit():
    R.mkdir(exist_ok=True); inventory=[]; tables={}
    for num,(name,expected,keys) in enumerate(SPEC,1):
        p=E/f'exp{num:03}'/name; d=pd.read_csv(p); tables[num]=d; k=keys.split()
        assert len(d)==expected and d.seed.nunique()==10,(num,len(d),d.seed.nunique())
        assert not d[[c for c in k if not (num==2 and c=='lam')]].isna().any().any() and not d[k].duplicated().any(),num
        if num==2: assert (d.lam.isna()==d.kind.eq("uniform")).all()
        for col in d.columns:
            if col.endswith('_cov') or col in ('coverage','budget_coverage','fixed_coverage','budget8_coverage','budget2_coverage','det_coverage','threshold_coverage','zero_scale_coverage'):
                a=d[col].dropna(); assert a.between(0,100).all(),(num,col)
        if {'truth','unique'}<=set(d):assert (d.unique<=d.truth).all(),num
        inventory.append(dict(experiment=num,table=p.relative_to(ROOT).as_posix(),rows=len(d),seeds=d.seed.nunique(),unique_keys=' '.join(k),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    # Compare restored aggregate to the five original task tables.
    p=E/'exp015';a=tables[15];b=pd.concat([pd.read_csv(p/f'val_{task}.csv') for task in ('digits','factorial','entangled','interaction','routes')],ignore_index=True);k=['task','seed','model','decoder']
    pd.testing.assert_frame_equal(a.sort_values(k).reset_index(drop=True),b.sort_values(k).reset_index(drop=True),check_dtype=False,rtol=1e-10,atol=1e-10)
    # Check later full validation grids, not just row counts.
    for i in range(11,17):
        d=tables[i]; tasks=d.task.unique(); seeds=d.seed.unique(); neural=d[~d.model.str.contains('lookup')]
        for model,g in neural.groupby('model'):
            assert g.groupby(['task','seed']).size().nunique()==1 and len(g.groupby(['task','seed']))==len(tasks)*len(seeds),(i,model)
    # Compile archived Python sources in memory. Flag obvious embedded credential patterns.
    paths=sorted(E.rglob('*.py')); pattern=re.compile(r'gh[pousr]_[A-Za-z0-9]{20,}|AKIA[A-Z0-9]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|sk-[A-Za-z0-9]{20,}')
    for path in paths:
        source=path.read_text(); compile(source,str(path),'exec'); assert not pattern.search(source),path
    pd.DataFrame(inventory).to_csv(R/'inventory.csv',index=False)
    # Exact source rows, equal-weight task/seed means. Profile memory uses the measured subset only.
    d=tables[12]; s=d[d.decoder=='stream']; stream=s[s.model=='fused_orthinit']; iid=d[(d.model=='fused_orthinit')&(d.decoder=='iid')]; dense=s[s.model=='dense_matched']; compact=s[s.model=='compact_orthinit']; cd=s[s.model=='compact_dense']; rows=[]
    def comparison(label,a,b,metric,units,exp):
        av=float(a[metric].mean());bv=float(b[metric].mean());row=dict(experiment=exp,comparison=label,metric=metric,units=units,candidate=av,baseline=bv,relative_change_pct=(av/bv-1)*100 if bv else None,delta=av-bv)
        # Pair only coverage estimates with complete task-seed observations.
        if 'cov' in metric:
            x=a.groupby('seed')[metric].mean(); y=b.groupby('seed')[metric].mean(); diff=x-y; assert len(diff)==10 and diff.notna().all()
            hw=float(t.ppf(.975,len(diff)-1)*diff.std(ddof=1)/np.sqrt(len(diff)));row.update(ci_low=float(diff.mean()-hw),ci_high=float(diff.mean()+hw),wins=int((diff>0).sum()))
        rows.append(row)
    comparison('Orthogonal SCN vs matched dense, both streaming',stream,dense,'b8_cov','%',12)
    comparison('Streaming vs IID, same SCN',stream,iid,'b8_cov','%',12)
    comparison('Streaming vs IID, same SCN',stream,iid,'b8_ms','ms',12)
    comparison('Streaming vs IID, same SCN',stream,iid,'peak_tensor_bytes','bytes',12)
    comparison('Compact SCN vs compact dense, both streaming',compact,cd,'b8_cov','%',12)
    comparison('Compact SCN vs full-size matched dense',compact,dense,'params','parameters',12)
    comparison('Compact SCN vs full-size matched dense',compact,dense,'deploy_bytes','bytes',12)
    d=tables[14]; comparison('Dense Adafactor vs dense Adam',d[d.model=='adafactor30'],d[d.model=='adam12'],'optimizer_state_bytes','bytes',14)
    d=tables[15]; comparison('Pair joint vs wider dense',d[d.model=='pair_input_rms'],d[(d.model=='densewide_rms')&(d.decoder=='bit')],'f256_cov','%',15)
    d=tables[16]; m=d[d.model=='mode50']; comparison('Mode distillation vs marginal distillation',m,d[d.model=='marginal'],'f256_cov','%',16)
    comparison('Mode distillation vs direct compact (total compute)',m,d[d.model=='direct_total'],'f256_cov','%',16)
    comparison('Mode distillation vs direct compact (student allowance)',m,d[d.model=='direct'],'f256_cov','%',16)
    pd.DataFrame(rows).to_csv(R/'headline_metrics.csv',index=False,float_format='%.8f')
    # Coverage from validation rows, each task and seed equally weighted.
    s.groupby(['model','task'])['b8_cov'].mean().unstack().to_csv(R/'exp012_coverage_by_task.csv',float_format='%.8f')
    d.groupby('model')[['f256_cov','total_train_ms','b4_cov']].mean().to_csv(R/'exp016_summary.csv',float_format='%.8f')
    report=dict(status='PASS',experiments=len(inventory),main_evaluation_rows=sum(r['rows'] for r in inventory),archived_python_files_compiled=len(paths),restored_exp015_shard_match=True,limitations='Structural and aggregate checks of historical data; not independent reproduction of all training runs or a security audit.')
    (R/'audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));return report

if __name__=='__main__':audit()
