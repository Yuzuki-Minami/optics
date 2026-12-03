"""Six-screen PDE bridge. Coordinates x,y and PDE time are dimensionless."""
from pathlib import Path
import ast, importlib.util, json, hashlib
import numpy as np
from scipy.signal import czt
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / '12.2/核心重设'
spec = importlib.util.spec_from_file_location('six_screen_core', SOURCE/'src/core.py')
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
DESIGN = json.loads((SOURCE/'results/prescriptions.json').read_text())['positive6']
FUN = {n:getattr(np,n) for n in ['exp','sin','cos','sqrt','abs','tanh','cosh','sinh']}
PRESETS = {
    '热传导': '-D*t*(kx**2+ky**2)',
    '平流': '-1j*t*(vx*kx+vy*ky)',
    '平流扩散': '-t*(D*(kx**2+ky**2)+1j*(vx*kx+vy*ky))',
    'Schrödinger': '-1j*hbar*t*(kx**2+ky**2)/(2*m)',
    'Airy（x方向）': '1j*t*kx**3',
    '四阶扩散': '-D*t*(kx**2+ky**2)**2',
    '反应扩散': 't*(r-D*(kx**2+ky**2))',
    '波动方程': '',
    '自定义': '-D*t*(kx**2+ky**2)',
}
DEFAULT = dict(dim=2,n=256,length=12.,scale_mm=.3,nm=560.5,t=.5,D=.5,
               vx=1.,vy=0.,hbar=1.,m=1.,r=.1,c=1.,kind='热传导',
               exponent=PRESETS['热传导'],initial='exp(-(x**2+y**2))',
               velocity='0',backend='ABCD',compensate=True,asm_n=32768,asm_span_mm=32.,asm_n2=2048)

def expression(source, env, shape):
    if len(source)>1000: raise ValueError('表达式过长')
    tree=ast.parse(source,mode='eval')
    allowed=(ast.Expression,ast.BinOp,ast.UnaryOp,ast.Call,ast.Name,ast.Load,
             ast.Constant,ast.Add,ast.Sub,ast.Mult,ast.Div,ast.Pow,ast.USub,ast.UAdd)
    for node in ast.walk(tree):
        if not isinstance(node,allowed): raise ValueError('只允许算术、变量与列出的数学函数')
        if isinstance(node,ast.Constant) and (type(node.value) not in (int,float,complex) or abs(node.value)>1e8):
            raise ValueError('数值常量无效或过大')
        if isinstance(node,ast.Name) and node.id not in env and node.id not in FUN:
            raise ValueError('未知变量：'+node.id)
        if isinstance(node,ast.Call) and (not isinstance(node.func,ast.Name) or node.func.id not in FUN or len(node.args)!=1 or node.keywords):
            raise ValueError('函数只接受一个参数')
        if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Pow):
            # Bound powers, including nested scalar powers, before evaluation.
            if not isinstance(node.right,ast.Constant) or not isinstance(node.right.value,(int,float)) or abs(node.right.value)>16:
                raise ValueError('幂指数须为绝对值不超过16的常数')
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        value=eval(compile(tree,'<formula>','eval'),{'__builtins__':{}},dict(FUN,**env))
        value=np.broadcast_to(np.asarray(value,dtype=complex),shape).copy()
    if not np.isfinite(value).all(): raise ValueError('表达式产生非有限值')
    return value

def ft(u): return np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(u)))
def ift(u): return np.fft.fftshift(np.fft.ifftn(np.fft.ifftshift(u)))
def rel(u,v):
    den=np.linalg.norm(v)
    return float(np.linalg.norm(u-v)/den) if den>1e-14 else None

def lct_spectrum(u,physical_x,freq,nm):
    """Collins integral from the EXISTING six-screen ABCD matrix, using CZT.
    Spectrum is expressed in the same units/order as unnormalized discrete FFT.
    The fixed Fourier plane coordinate is y=K*f, not a wavelength-fitted scale.
    """
    A,B,C,D=[float(v[0]) for v in core.matrix(DESIGN,nm)]
    s=nm*1e-9*B
    if s<=0: raise ValueError('当前处方需要正 B')
    q=1/(np.pi*(.0003**2));amp=1.+0j;lam=nm*1e-9
    for a,b,z in zip(DESIGN['a_per_m'],DESIGN['b_per_m'],DESIGN['gaps_m']):
        q+=1j*(a+b*nm/560.5)/lam
        fac=1+1j*lam*z*q;amp/=np.sqrt(fac);q/=fac
    # Branch-continuous metaplectic prefactor from a fixed analytic Gaussian.
    pref=amp/np.sqrt(1/(1/(np.pi*.0003**2)-1j*A/s))
    dx=physical_x[1]-physical_x[0];out=u.copy();n=len(physical_x)
    target=core.K*freq/s
    for axis in range(u.ndim):
        sh=[1]*u.ndim;sh[axis]=n
        out*=np.exp(1j*np.pi*A*physical_x**2/s).reshape(sh)
        out=czt(out,m=n,w=np.exp(-2j*np.pi*(target[1]-target[0])*dx),
                a=np.exp(2j*np.pi*target[0]*dx),axis=axis)
        out*=np.exp(-2j*np.pi*target*physical_x[0]).reshape(sh)
    y=core.K*freq
    phase1=np.angle(pref)+np.pi*D*y*y/s
    phase=phase1 if u.ndim==1 else phase1[:,None]+phase1[None,:]
    corrected=out*(abs(pref)*np.sqrt(core.K))**u.ndim
    return corrected*np.exp(1j*phase),corrected,dict(A=A,B=B,C=C,D=D,scale_ratio=s/core.K),phase

def solve(config):
    p=dict(DEFAULT,**config);n=int(p['n']);dim=int(p['dim'])
    if dim not in (1,2) or n not in (64,128,256,512,1024):raise ValueError('维度或网格不支持')
    for key in ['length','scale_mm','m','c']:
        if not np.isfinite(p[key]) or p[key]<=0: raise ValueError(key+' 必须为有限正数')
    for key in ['t','D','vx','vy','hbar','r','nm']:
        if not np.isfinite(p[key]):raise ValueError(key+' 必须有限')
    if not 380<=p['nm']<=780: raise ValueError('处方验证波长范围为380–780 nm')
    if p['backend'] not in ('ABCD','ASM'):raise ValueError('未知传播模型')
    x=(np.arange(n)-n//2)*p['length']/n;ell=p['scale_mm']*.001
    k=2*np.pi*np.fft.fftshift(np.fft.fftfreq(n,p['length']/n))
    X,Y=np.meshgrid(x,x) if dim==2 else (x,0.)
    KX,KY=np.meshgrid(k,k) if dim==2 else (k,0.)
    shape=(n,n) if dim==2 else (n,)
    env={key:p[key] for key in ['t','D','vx','vy','hbar','m','r','c']};env.update(pi=np.pi)
    initial=expression(p['initial'],dict(env,x=X,y=Y),shape)
    velocity=expression(p['velocity'],dict(env,x=X,y=Y),shape) if p['kind']=='波动方程' else np.zeros(shape,complex)
    if p['kind']=='波动方程':
        omega=p['c']*np.sqrt(KX*KX+KY*KY)
        H=np.cos(omega*p['t']);G=p['t']*np.sinc(omega*p['t']/np.pi)
    else:
        exponent=expression(p['exponent'],dict(env,kx=KX,ky=KY,k2=KX*KX+KY*KY),shape)
        if np.max(exponent.real)>30:raise ValueError('指数实部超过30：高频放大/病态演化，拒绝计算')
        H=np.exp(exponent);G=np.zeros(shape)
    raw=np.zeros(shape,complex);fixed=raw.copy();diag={};freq=k/(2*np.pi*ell)
    for u,transfer in [(initial,H),(velocity,G)]:
        if not np.any(u):continue
        a,b,d,phase=lct_spectrum(u,x*ell,freq,p['nm']);diag.update(d)
        if p['backend']=='ASM':
            an=int(p['asm_n'] if dim==1 else p['asm_n2']);span=float(p['asm_span_mm'])*.001
            allowed=(16384,32768,65536,131072) if dim==1 else (512,1024,2048,4096)
            if an not in allowed or not .008<=span<=.128:raise ValueError('ASM 网格或窗口不支持')
            xx=(np.arange(an)-an//2)*span/an
            if p['length']*ell>span:raise ValueError('ASM窗口必须覆盖PDE输入窗口')
            # Evaluate original expression on the physical fine grid, truncate to the declared input window.
            expr=p['initial'] if u is initial else p['velocity']
            yy=core.K*freq
            if dim==1:
                fine=expression(expr,dict(env,x=xx/ell,y=0.),xx.shape)
                fine[abs(xx)>=p['length']*ell/2]=0
                field,diagnostic=core.propagate_field(DESIGN,p['nm'],fine,span)
                samples=np.interp(yy,xx,field.real,left=0,right=0)+1j*np.interp(yy,xx,field.imag,left=0,right=0)
                a=samples*np.sqrt(core.K)/(ell*p['length']/n)
                b=a*np.exp(-1j*phase)
            else:
                fine=expression(expr,dict(env,x=xx[None,:]/ell,y=xx[:,None]/ell),(an,an))
                outside=abs(xx)>=p['length']*ell/2
                fine[outside,:]=0;fine[:,outside]=0
                field,diagnostic=core.propagate_field_2d(DESIGN,p['nm'],fine,span)
                del fine
                # Remove known quadratic phase BEFORE interpolation, to avoid sampling
                # rapid carrier curvature. This is a fixed prescription, never an answer fit.
                A,B,C,DD=[float(v[0]) for v in core.matrix(DESIGN,p['nm'])]
                s=p['nm']*1e-9*B
                piston=phase[n//2,n//2]
                chirp=np.exp(-1j*np.pi*DD*xx**2/s)
                field*=chirp[:,None];field*=chirp[None,:];field*=np.exp(-1j*piston)
                indexes=(yy-xx[0])/(span/an);iy,ix=np.meshgrid(indexes,indexes,indexing='ij')
                samples=map_coordinates(field,[iy,ix],order=3,mode='constant',cval=0.)
                b=samples*core.K/(ell*p['length']/n)**2
                a=b*np.exp(1j*phase)
            for key,value in diagnostic.items():
                diag[key]=max(diag.get(key,0.),value) if key in ('tail','edge') else value
            diag['frequency_coverage']=float(np.mean((yy>=xx[0])&(yy<=xx[-1])))**dim
            diag['asm_pitch_um']=span/an*1e6
            diag['asm_points_per_axis']=an
        raw+=a*transfer;fixed+=b*transfer
    reference=ift(ft(initial)*H+ft(velocity)*G)
    raw=ift(raw);fixed=ift(fixed);out=fixed if p['compensate'] else raw
    metrics=dict(complex_relative=rel(out,reference),raw_complex_relative=rel(raw,reference),
                 compensated_complex_relative=rel(fixed,reference),intensity_relative=rel(abs(out)**2,abs(reference)**2),
                 absolute_rms=float(np.sqrt(np.mean(abs(out-reference)**2))),
                 max_absolute=float(np.max(abs(out-reference))),modulator_max=float(np.max(abs(H))),
                 velocity_modulator_max=float(np.max(abs(G))),**diag)
    warnings=['参考解为有限周期窗口的离散谱解；不等同于无限域解析解。',
              '调制、逆Fourier变换和复场读出为理想新增模块；不是已建成硬件。',
              '当前结果未经网格/窗口收敛验证；请加密和扩窗比较。']
    if p['backend']=='ABCD':warnings.append('二维为旋转对称六面处方的近轴可分离推广，不是二维角谱验收。')
    if max(metrics['modulator_max'],metrics['velocity_modulator_max'])>1+1e-10:warnings.append('调制幅值超过1：无源器件需整体衰减并记录增益恢复，或增加有源模块。')
    boundary=max(float(np.max(abs(initial[0]))),float(np.max(abs(initial[-1]))))
    if dim==2:boundary=max(boundary,float(np.max(abs(initial[:,0]))),float(np.max(abs(initial[:,-1]))))
    if boundary>1e-3*max(1e-30,float(np.max(abs(initial)))):warnings.append('初值边界不可忽略：有限窗口截断可能主导误差。')
    if diag.get('tail',0)>1e-5 or diag.get('edge',0)>1e-5:warnings.append('角谱高频尾部/窗口边缘功率偏高，需加密或扩窗。')
    if diag.get('frequency_coverage',1)<1:warnings.append('部分PDE频率超出ASM输出窗口，采用零填充；需扩窗检查。')
    provenance={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
                [SOURCE/'src/core.py',SOURCE/'results/prescriptions.json',Path(__file__)]}
    return dict(config=p,x=x,k=k,initial=initial,velocity=velocity,reference=reference,output=out,raw=raw,
                compensated=fixed,H=H,G=G,metrics=metrics,warnings=warnings,provenance=provenance)

def refinement(result):
    p=dict(result['config'])
    if p['backend']=='ASM':
        key='asm_n' if p['dim']==1 else 'asm_n2'
        if p[key]>=(131072 if p['dim']==1 else 4096):raise ValueError('已达到ASM加密上限')
        p[key]*=2
    else:
        if p['n']>=1024:raise ValueError('已达到二维网格上限')
        p['n']*=2
    fine=solve(p)
    sample=fine['output'] if p['backend']=='ASM' else fine['output'][tuple(slice(None,None,2) for _ in range(p['dim']))]
    return dict(relative_change=rel(result['output'],sample),absolute_rms_change=float(np.sqrt(np.mean(abs(result['output']-sample)**2))),
                parameter=key if p['backend']=='ASM' else 'n',fine_config=p,
                note='固定窗口传播网格加密差；需结合边缘功率和扩窗检查。')

def window_check(result):
    p=dict(result['config'])
    if p['backend']!='ASM':raise ValueError('扩窗检查用于ASM传播窗口')
    key='asm_n' if p['dim']==1 else 'asm_n2'
    if p[key]>=(131072 if p['dim']==1 else 4096) or p['asm_span_mm']>64:raise ValueError('扩窗将超过网格/窗口上限')
    p[key]*=2;p['asm_span_mm']*=2
    wide=solve(p)
    return dict(relative_change=rel(result['output'],wide['output']),fine_config=p,
                note='传播窗口翻倍并保持像素间距；PDE输入与输出网格固定。')

def export(result,path):
    path=Path(path)
    np.savez_compressed(path,**{k:result[k] for k in ['x','k','initial','velocity','reference','output','raw','compensated','H','G']})
    path.with_suffix('.json').write_text(json.dumps({k:result[k] for k in ['config','metrics','warnings','provenance','refinement','window_check'] if k in result},ensure_ascii=False,indent=2),encoding='utf-8')
