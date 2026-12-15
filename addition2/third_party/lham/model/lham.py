"""Independent hypotheses reconstructed from LHAM's paper, NOT author code.

Policy 0 follows the stated AAP equation (8); policy 1 uses the printed Stage-1
LUT INITs and equation (8) in later stages; policy 2 extends the Stage-1 OR
interpretation to all stages. None is certified as the author's implementation.
"""
import numpy as np

CONFIGS={'LHAM_Acc':'4444444','LHAM1':'1234344','LHAM2':'0123243',
         'LHAM3':'0113133','LHAM4':'0011022'}

def group(a,b,nacc,stage,policy,x=None,y0=None,y1=None):
    carry=np.zeros_like(a);s=np.zeros_like(a)
    for m in range(8):
        p=((a>>m)^(b>>m))&1
        gp=((a>>(m-1))&(b>>(m-1)))&1 if m else np.zeros_like(a)
        approximate=m//2<4-nacc
        if approximate and m%2==0 and m>0:
            # Stage 1 Fig.8 drops X[m-1], keeping the remaining Y factor.
            gp=(((x>>m)&1)&y0&y1) if stage==1 else ((a>>(m-1))&1)
        use_or=approximate and (policy==2 or (policy==1 and stage==1))
        cp=(p|gp) if use_or else (p^gp)
        cg=np.zeros_like(a) if approximate else p&gp
        s|=(cp^carry)<<m
        carry=cg|(cp&carry)
    high=carry+(((a>>7)&(b>>7))&1)
    return s,high

def multiply(x,y,config,policy=1):
    digits=[int(c) for c in config]
    stage1=[]
    for i in range(4):
        y0=(y>>(2*i))&1;y1=(y>>(2*i+1))&1
        a=(x*y0)>>1;b=x*y1
        s,c=group(a,b,digits[i],1,policy,x,y0,y1)
        stage1.append((x*y0&1)|(s<<1)|(c<<9))
    stage2=[]
    for i in range(2):
        a,b=stage1[2*i],stage1[2*i+1]
        s,c=group(a>>2,b&255,digits[i+4],2,policy)
        stage2.append(((a&3)|(s<<2)|(((b>>8)+c)<<10))&4095)
    a,b=stage2
    s,c=group(a>>4,b&255,digits[6],3,policy)
    return ((a&15)|(s<<4)|(((b>>8)+c)<<12))&65535
