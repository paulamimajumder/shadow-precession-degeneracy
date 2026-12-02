import numpy as np,json
from scipy.optimize import brentq,minimize_scalar
from scipy.interpolate import CubicSpline
from functools import lru_cache
import matplotlib.pyplot as plt

def nvals(f,r,q):
 if f=='B':
  s=r*r+q*q; return 2*r*r/s**1.5,4*r/s**1.5-6*r**3/s**2.5,4/s**1.5-30*r*r/s**2.5+30*r**4/s**3.5
 return 2/r-q*q/r**2,-2/r**2+2*q*q/r**3,4/r**3-6*q*q/r**4

def delta(f,r,j,q):
 n,d,dd=nvals(f,r,q); return r*r*(1-n)+j*j,2*r*(1-n)-r*r*d,2*(1-n)-4*r*d-r*r*dd

def horizon(f,j,q):
 if f!='B': return 1+np.sqrt(1-j*j-q*q) if j*j+q*q<1 else np.nan
 m=minimize_scalar(lambda r:delta(f,r,j,q)[0],bounds=(.3,2),method='bounded'); return brentq(lambda r:delta(f,r,j,q)[0],m.x,3) if m.fun<0 else np.nan

def orbit(f,r,j,q):
 n,d,dd=nvals(f,r,q); w=np.sqrt(-d/(2*r)); x=w/(1+j*w); P=1-n+2*j*w-r*r*w*w
 E=(1-n+j*w)/np.sqrt(P); L=(w*(r*r+j*j)-j*n)/np.sqrt(P); ut=(1+j*w)/np.sqrt(P)
 D,Dp,Dpp=delta(f,r,j,q); A=E*(r*r+j*j)-j*L; B=r*r+(L-j*E)**2
 Rpp=8*r*r*E*E+4*E*A-Dpp*B-4*r*Dp-2*D
 return x,np.sqrt(P),-Rpp/(2*r**4*ut**2*x*x),(L*L+j*j*(1-E*E))/(r**4*ut**2*x*x)

def isco(f,j,q):
 h=horizon(f,j,q); rr=np.linspace(h+1e-5,20,600); v=orbit(f,rr,j,q)[2]; ix=np.where((v[:-1]<0)&(v[1:]>0))[0]; r=brentq(lambda r:orbit(f,r,j,q)[2],rr[ix[-1]],rr[ix[-1]+1]); assert orbit(f,r,j,q)[3]>0; return r,orbit(f,r,j,q)[0]

def shadow(f,j,q,n=1000):
 if j<1e-5:
  r=brentq(lambda r:2*(1-nvals(f,r,q)[0])+r*nvals(f,r,q)[1],horizon(f,j,q)+1e-5,6); return r/np.sqrt(1-nvals(f,r,q)[0])
 th=np.deg2rad(17); h=horizon(f,j,q)
 def b(r):
  D,Dp,_=delta(f,r,j,q); xi=(r*r+j*j-4*r*D/Dp)/j; return 16*r*r*D/Dp**2-(xi-j)**2+j*j*np.cos(th)**2-xi*xi/np.tan(th)**2,xi
 rr=np.linspace(h+1e-6,6,3000); v=b(rr)[0]; ii=np.where(v>=0)[0]; lo=brentq(lambda r:b(r)[0],rr[ii[0]-1],rr[ii[0]]); hi=brentq(lambda r:b(r)[0],rr[ii[-1]],rr[ii[-1]+1]); r=lo+(hi-lo)*(1-np.cos(np.linspace(0,np.pi,n)))/2; z,xi=b(r); return np.sqrt(abs(2*np.trapz(np.sqrt(np.maximum(z,0)),-xi/np.sin(th)))/np.pi)

def vec(f,j,q):
 r0,xi=isco(f,j,q); vals=[]
 for x in [.03,.05]:
  r=brentq(lambda r:orbit(f,r,j,q)[0]-x,r0,40); _,P,R,T=orbit(f,r,j,q); assert min(R,T)>0; vals.append([P,np.sqrt(R),np.sqrt(T)])
 return np.r_[shadow(f,j,q),xi,np.array(vals).T.ravel()]
sets=[[0],[0,1],[0,1,4,5,6,7],[0,1,2,3],list(range(8))]
if __name__=='__main__':
 import warnings; warnings.filterwarnings('ignore')
 grid=np.linspace(0,.998,500); K=np.array([vec('K',j,0) for j in grid]); spl=CubicSpline(grid,K); rows=[]
 for f,j0,q in [('B',.9,q) for q in [.1,.2,.3,.425]]+[('KN',.9,q) for q in [.15,.3,.45]]+[('B',.6,.3)]:
  target=shadow('K',j0,0); old=json.load(open('epi_results.json')); a0=next(t['a'] for t in old if t['fam']==f and t['aK']==j0 and t['p']==q); j=brentq(lambda j:shadow(f,j,q)-target,a0-.002,a0+.002)
  D=vec(f,j,q); fits=[]
  for tol in [.01,.05,.1]:
   sig=D*np.array([tol,.05,.01,.01,.01,.01,.01,.01]); out=[]
   for ix in sets:
    fun=lambda a:np.sum(((spl(a)[ix]-D[ix])/sig[ix])**2); m=minimize_scalar(fun,bounds=(0,.998),method='bounded'); out.append([m.x,fun(m.x)])
   dj=1e-5; dp=1e-5; vj=(vec(f,j+dj,q)-vec(f,j-dj,q))/(2*dj)/sig; vp=(vec(f,j,np.sqrt(q*q+dp))-vec(f,j,np.sqrt(q*q-dp)))/(2*dp)/sig
   sens=[]
   for ix in sets[2::2]:
    u=vj[ix]; v=vp[ix]; sens.append(float(np.linalg.norm(v-u*(u@v)/(u@u))))
   fits.append(dict(tol=tol,fit=out,sens=sens))
  rows.append(dict(f=f,j0=j0,q=q,j=j,D=D.tolist(),fits=fits)); print(f,q,j,fits[0],flush=True)
 json.dump(rows,open('joint_results.json','w'),indent=2)
