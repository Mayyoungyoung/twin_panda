"""Offline trajectory preview on 901. Uses the local driver sampler only."""
import argparse
from pathlib import Path
import numpy as np
from skills import validated,load,map_program,limit
from vision import station as s,save_json
from registration import stage_data
from frozen_skills import complete
from skills import JOINT_TCP_MAX, RAMP_ACCEL_MAX, JOINT


def preview(root):
    entry=validated(root,root/'selected.json')
    data=stage_data(load(root/'scene.json'))
    lib=s.load_driver()
    res={};durations={}
    for name,profile in map_program(entry).items():
        peaks=[]
        plan=complete(data[name])
        for m in plan.steps:
            if not isinstance(m,s.Motion):continue
            limit(m,s,profile)
            q=m.points[0]
            sec=m.seconds(q)
            ts=np.arange(0,max(.4,sec)+.56,.001)
            path=np.empty((len(ts),7))
            s.check(lib.joint_sample(m.coeff,len(m.coeff),sec,q,ts,len(ts),path))
            dq=np.diff(path,axis=0)*1000
            acc=np.diff(dq,axis=0)*1000
            if np.max(abs(dq)/s.JOINT_RATES)>JOINT+1e-5 or np.max(abs(acc))>RAMP_ACCEL_MAX+.001 or not np.isfinite(path).all():raise ValueError('trajectory limits '+name)
            pts=path[::10]
            xyz=np.array([s.kinematics(v)[0][:3,3] for v in pts])
            vmax=max(np.linalg.norm(np.diff(xyz,axis=0),axis=1))*1e5
            if not np.isfinite(vmax) or vmax>JOINT_TCP_MAX*1000+.01:
                raise ValueError('TCP translation limit '+name)
            peaks.append([vmax,np.max(abs(dq)/s.JOINT_RATES),np.max(abs(acc))])
        res[name]=np.max(peaks,axis=0)
        for jaw in plan.steps:
            if isinstance(jaw,s.Jaw):limit(jaw,s,profile)
        durations[name]=s.verify(plan,lib)[1]
        print(name,res[name],durations[name])
    save_json(root/'offline_speed_1_6.json',dict(candidate=entry['name'],units=['tcp_mm_per_s','joint_rate_fraction','acceleration_rad_s2'],maxima=res,durations=durations,hardware=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    preview(parser.parse_args().root.resolve())
