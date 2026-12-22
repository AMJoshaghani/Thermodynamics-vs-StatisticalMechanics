"""Melting a 5-cm cube in an open bowl.
Units: SI except where marked. Creates CSV files next to this script.
The statistical model is an effective NpT ensemble.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from numba import njit
from iapws import IAPWS95
from iapws._iapws import _Ice
from pathlib import Path
import csv
OUT=Path(__file__).resolve().parent
P=0.1   # MPa; one bar
M=.01801528
R=8.31446261815324
length=.050
T0=258.15
Tb=298.15
Tm=270.
L=5430.
ci=59.6
cw=99.0
def ice(t): return _Ice(t,P)
def water(t): return IAPWS95(T=t,P=P)
def csvout(name,heads,rows):
    with open(OUT/(name+'.csv'),'w',newline='') as z:
        wr=csv.writer(z);wr.writerow(heads.split());wr.writerows(rows)
# IAPWS-95 and R10-06(2009), matching chemical potentials
Tr=brentq(lambda t: ice(t)['g']-water(t).g,273.15,273.155)
a,b,c,d=ice(T0),ice(Tr),water(Tr),water(Tb)
rho0=a["rho"]
mass=rho0*length**3
n=mass/M
ref=np.diff([a['h'],b['h'],c.h,d.h])*1000*mass
Sref=(d.s-a['s'])*1000*mass
def bulk(t=Tm,cs=ci,cl=cw,latent=L):
    return n*np.array([cs*(t-T0),latent,cl*(Tb-t)])
stat=bulk()
Sstat=n*(ci*np.log(Tm/T0)+L/Tm+cw*np.log(Tb/Tm))
# effective NpT two-branch model, molar free-energy difference
def prob(t,N):
    u=(t-Tm)/Tm
    dg=-L*u+(cw-ci)*Tm*(u-(1+u)*np.log1p(u))
    return expit(-N*dg/(R*t))
def H(t,N):
    p=prob(t,N)
    return (1-p)*ci*(t-Tm)+p*(L+cw*(t-Tm))
def mc():
    rng=np.random.default_rng(13579)
    rows=[]
    for N in [480,4800,48000]:
        low,high=[brentq(lambda t:prob(t,N)-q,267,273) for q in [.1,.9]]
        print('N, width K',N,high-low)
        temps=np.unique(np.r_[np.linspace(T0,Tb,81),np.linspace(low,high,21),Tm])
        first=len(rows)
        for t in temps:
            p=prob(t,N); lq=rng.random(100000)<p
            cp=np.where(lq,cw,ci)
            # Conditional gamma distribution for the extensive thermal energy,
            # then normalized to J/mol. Shape=N*cp/R, scale=RT/N.
            y=L*lq-cp*Tm+rng.gamma(N*cp/R,R*t/N)
            rows.append([N,t,p,lq.mean(),H(t,N),y.mean(),y.std(ddof=1)/np.sqrt(y.size),
                        N*y.var(ddof=1)/(R*t*t)])
        print('MC Q kJ, standard error kJ',n*(rows[-1][5]-rows[first][5])/1000,
              n*np.hypot(rows[-1][6],rows[first][6])/1000)
    csvout('ensemble','N T_K p_exact p_sample H_exact_J_mol H_sample_J_mol SE_J_mol Cp_sample_J_mol_K',rows)
# Here and below: the transfer constants are hypotheses, in SI.
from math import exp,log,tanh,sqrt,pi
@njit
def sat(T,solid=False):
    # Murphy and Koop (2005), eqs. 7,10 in Pa
    if solid:
        return exp(9.550426-5723.265/T+3.53068*log(T)-.00728332*T)
    return exp(54.842763-6763.22/T-4.210*log(T)+.000367*T+
        tanh(.0415*(T-218.8))*(53.878-1331.22/T-9.44523*log(T)+.014025*T))
@njit
def W(pv):
    return .62198*pv/(P*1e6-pv)
@njit
def volume(z,r,k):
    return pi*z*(r*r+r*k*z+k*k*z*z/3)
@njit
def geo(ms,mw,r,k,rs,rw):
    side=(ms/rs)**(1/3)
    draft=rs/rw*side
    flo=ms>0 and mw>0 and volume(draft,r,k)<=(ms+mw)/rw
    # Floating displaces ms/rw. Bottom-supported displaces z*side**2.
    occupied=0. if flo else side**2
    target=(ms+mw)/rw if flo else mw/rw
    z=target/(pi*r*r-occupied)
    for j in range(6):
        z-=(volume(z,r,k)-occupied*z-target)/(pi*(r+k*z)**2-occupied)
    d=draft if flo else (z if ms>0 else 0.)
    Ab=0. if flo else side**2
    Awi=4*side*d+(side**2 if flo else 0.)
    Ai=side**2+4*side*(side-d)
    Aw=pi*(r+k*z)**2-side**2 if mw>0 else 0.
    Awb=pi*r*r-Ab+pi*(2*r+k*z)*z*sqrt(1+k*k) if mw>0 else 0.
    # A small amount of water wets only part of the floor.
    phi=min(1.,max(z,0.)/.001)
    return side,z,d,flo,Ab,Awi,Ai,Aw*phi,Awb*phi
def material(statistical):
    # H=0 for ice at melting, H=L for liquid at melting. Tables in J/kg.
    ti=np.linspace(T0,Tr,101);tw=np.linspace(Tr,Tb,151)
    hi=np.array([ice(t)['h']-b['h'] for t in ti])*1000
    hw=np.array([water(t).h-c.h for t in tw])*1000
    if statistical:
        return Tm,L/M,ti*0+np.linspace(T0,Tm,len(ti)),np.linspace(T0-Tm,0,len(ti))*ci/M,np.linspace(Tm,Tb,len(tw)),np.linspace(0,Tb-Tm,len(tw))*cw/M
    return Tr,ref[1]/mass,ti,hi,tw,hw
@njit
def run(mat,r=.045,k=.6,rh=.50,h=5.,G=.20,C=210.,ub=60.,uw=120.,ui=100.,
        dt=.5,stop=12*3600,cover=False,m0=mass):
    tm,lf,ti,hi,tw,hw=mat
    rs=rho0;rw=1000.;eps=.96;sigma=5.670374419e-8
    Wa=W(rh*sat(Tb))
    # Three energy stores: bowl, ice and liquid. ew excludes liquid latent heat.
    Tpan=Tb;ms=m0;mw=0.;es=ms*hi[0];ew=0.;initial=es
    Ein=0.;dm=0.;inflow=0.;outflow=0.;maxerr=0.
    hits=np.full(9,np.nan);data=np.zeros((int(stop/60)+2,13));row=0
    steps=int(round(60/dt))
    for j in range(int(round(stop/dt))+1):
        t=j*dt
        cold=es<0. and ms>0.
        Ts=np.interp(es/ms,hi,ti) if cold else tm
        Tw=np.interp(ew/mw,hw,tw) if mw>0. else tm
        side,z,draft,flo,Ab,Awi,Ai,Aw,Awb=geo(ms,mw,r,k,rs,rw)
        if not cold and np.isnan(hits[0]): hits[0]=t
        if ms<=.5*m0 and np.isnan(hits[1]): hits[1]=t
        if flo and np.isnan(hits[2]):
            hits[2]=t;hits[3]=ms*1000;hits[4]=z*1000
        if ms==0. and np.isnan(hits[5]):
            hits[5]=t;hits[6]=Tw-273.15;hits[7]=mw*1000
        if ms==0. and Tw>=Tb-.1 and np.isnan(hits[8]): hits[8]=t
        # Air-side heat and mass, positive into sample.
        qi=Ai*(h*(Tb-Ts)+eps*sigma*(Tb**4-Ts**4))
        qw=Aw*(h*(Tb-Tw)+eps*sigma*(Tb**4-Tw**4))
        ji=Ai*h/1020*(Wa-W(sat(Ts,cold)))
        jw=Aw*h/1020*(Wa-W(sat(Tw))) if not(cover and ms==0.) else 0.
        if j%steps==0:
            data[row]=np.array([t/60,ms*1e3,mw*1e3,side*1000,z*1000,draft*1000,
               Ts-273.15 if ms>0 else np.nan,Tw-273.15 if mw>0 else np.nan,
               Tpan-273.15,1. if flo else 0.,dm*1e3,(ji+jw)*3.6e6,Ein/1000])
            row+=1
        if t>=stop: break
        qbi=ub*Ab*(Tpan-Ts);qbw=uw*Awb*(Tpan-Tw);qwi=ui*Awi*(Tw-Ts)
        qb=G*(Tb-Tpan)
        Tpan+=dt*(qb-qbi-qbw)/C
        # Vapor energy reference consistent with the phase receiving vapor.
        hv_i=es/ms+2.834e6 if cold else lf+2.50e6
        hv_w=lf+2.50e6+(ew/mw if mw>0 else 0.)
        Ein+=dt*(qb+qi+qw+ji*hv_i+jw*hv_w)
        dm+=dt*(ji+jw)
        inflow+=dt*(max(ji,0.)+max(jw,0.))
        outflow+=dt*(min(ji,0.)+min(jw,0.))
        if cold:
            ms+=ji*dt
            es+=dt*(qi+qbi+ji*hv_i)
            energy=max(0.,es)
            es=min(0.,es)
        else:
            energy=dt*(qi+qbi+qwi+ji*2.50e6)
            mw+=ji*dt
        melt=min(ms,energy/lf)
        ms-=melt;mw+=melt+jw*dt
        ew+=dt*(qw+qbw-qwi+jw*(hv_w-lf))+energy-melt*lf
        err=abs(es+mw*lf+ew+C*(Tpan-Tb)-initial-Ein)
        maxerr=max(err,maxerr)
        if mw<0 or ms<0 or ew<-.001 or abs(ms+mw-m0-dm)>1.e-9 or (mw>0 and ew/mw>hw[-1]+.1):
            raise ValueError('outside model range; check assumptions or decrease dt')
    return hits,data[:row],maxerr,inflow*1000,outflow*1000
def main():
    print('kg, mol, rho, Tm, edge for 100g in cm',mass,n,rho0,Tr,100*(.1/rho0)**(1/3))
    print('dewpoint',brentq(lambda t:sat(t)-.5*sat(Tb),273.,Tb)-273.15)
    for name,q,s in [('reference',ref,Sref),('stat',stat,Sstat)]:
        print(name,q,q.sum(),s,s-q.sum()/Tb)
    csvout('energy','model ice_J melt_J water_J total_J dS_J_K Sgen_fixed_mass_J_K',
           [[name,*q,q.sum(),s,s-q.sum()/Tb] for name,q,s in [('reference',ref,Sref),('stat',stat,Sstat)]])
    print('gap',stat-ref,'relative',stat.sum()/ref.sum()-1)
    for end in [285.,Tb]:
        print(end,mass*(water(end).h-a['h'])*1e3,n*(H(end,4800)-H(T0,4800)))
    mc()
    results=[]
    scenarios={'base':{},'dt025':{'dt':.25},'dt1':{'dt':1.},
      'RH30':{'rh':.30},'RH70':{'rh':.70},'h3':{'h':3.},'h8':{'h':8.},
      'G010':{'G':.10},'G030':{'G':.30},'ice_water50':{'ui':50.},'ice_water200':{'ui':200.},
      'bottom8cm':{'r':.04},'bottom12cm':{'r':.06},
      'suppress_evap_after_melt':{'cover':True}}
    for statflag,name in enumerate(['reference','stat']):
        mat=material(statflag)
        for case,opts in scenarios.items():
            cfg=dict(r=.045,k=.6,rh=.5,h=5.,G=.20,C=210.,ub=60.,uw=120.,ui=100.,dt=.5,stop=43200,cover=False,m0=mass)
            cfg.update(opts)
            ev,data,err,ip,op=run(mat,**cfg)
            assert err<1e-4
            ev[[0,1,2,5,8]]/=60
            print(name,case,ev.round(4),data[-1,[2,7,11]].round(4),err)
            results.append([name,case,*ev,*data[-1,[2,7,11]],err,ip,op])
            if case in ('base','suppress_evap_after_melt'):
                csvout(name+'_'+case,'minute ice_g water_g side_mm depth_mm submerged_height_mm ice_C water_C bowl_C floats net_vapor_g vapor_g_hr external_energy_kJ',data)
    csvout('events','model case melt_start_min half_initial_ice_min float_min ice_at_float_g depth_at_float_mm melt_end_min water_at_melt_C water_at_melt_g reaches_24p9_min water_12h_g water_12h_C vapor_12h_g_per_hour balance_error_J vapor_gain_g vapor_loss_signed_g',results)
if __name__=='__main__':main()
