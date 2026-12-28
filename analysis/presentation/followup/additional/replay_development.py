"""Calculate development-set mean-loss changes from historical aggregate endpoints.
This is aggregate arithmetic, not a fresh evaluation of the development images.
"""
import argparse
from pathlib import Path
import pandas as pd

def run(data,norms,out):
    a=pd.read_csv(data,float_precision='round_trip');n=pd.read_csv(norms,float_precision='round_trip');k=['panel','model','role']
    assert not a.duplicated(k).any() and not n.duplicated(k).any() and len(n)==92 and len(a)==36
    a['damage_ce']=a.perturbed_ce-a.clean_ce
    z=n.merge(a,on=k,how='left',validate='one_to_one');z['damage_milli_ce']=1000*z.damage_ce
    z['development_endpoint_available']=z.damage_ce.notna();assert z.development_endpoint_available.sum()==36
    z.to_csv(out,index=False);return z
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--norms',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.data,a.norms,a.out)
