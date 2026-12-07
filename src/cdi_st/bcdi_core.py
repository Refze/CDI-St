from __future__ import annotations
import os,warnings,re,tempfile
from pathlib import Path
from collections import Counter
from math import gcd
from functools import reduce
import numpy as np, pandas as pd
from diffpy.structure import Atom, Lattice, Structure
from pymatgen.core.structure import Structure as PmgStructure
from pymatgen.core.lattice import Lattice as PmgLattice
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
try:
    import xrayutilities as xu; _HAS_XU=True
except: xu=None; _HAS_XU=False
warnings.filterwarnings('ignore')
if __package__: from . import facets, ortho, defects, theme as _th
else: import facets, ortho, defects, theme as _th

def _6c_R3m(z):
    return [[0,0,z%1],[2/3,1/3,(z+1/3)%1],[1/3,2/3,(z+2/3)%1],[0,0,(1-z)%1],[2/3,1/3,(1-z+1/3)%1],[1/3,2/3,(1-z+2/3)%1]]
def _3a_R3m():
    return [[0,0,0],[2/3,1/3,1/3],[1/3,2/3,2/3]]
def _3_from_6c_R3m(z):
    return [[0,0,z%1],[2/3,1/3,(z+1/3)%1],[1/3,2/3,(z+2/3)%1]]

# counting=True -> hybrid photon-counting pixel detector: Poisson only, no read noise
DETECTOR_PRESETS={
    'Custom':{'nx':128,'ny':128,'pixel_um':55.0,'counting':True,'dark_cps':0.0},
    'Eiger2 500K':{'nx':1028,'ny':512,'pixel_um':75.0,'counting':True,'dark_cps':0.0},
    'Eiger2 1M':{'nx':1028,'ny':1062,'pixel_um':75.0,'counting':True,'dark_cps':0.0},
    'Eiger2 4M':{'nx':2068,'ny':2162,'pixel_um':75.0,'counting':True,'dark_cps':0.0},
    'Maxipix 1x1':{'nx':256,'ny':256,'pixel_um':55.0,'counting':True,'dark_cps':0.0},
    'Maxipix 2x2':{'nx':516,'ny':516,'pixel_um':55.0,'counting':True,'dark_cps':0.0},
    'Merlin Quad':{'nx':512,'ny':512,'pixel_um':55.0,'counting':True,'dark_cps':0.0},
    'Pilatus 100K':{'nx':487,'ny':195,'pixel_um':172.0,'counting':True,'dark_cps':0.0},
    'Pilatus 300K':{'nx':487,'ny':619,'pixel_um':172.0,'counting':True,'dark_cps':0.0},
    'Timepix3':{'nx':256,'ny':256,'pixel_um':55.0,'counting':True,'dark_cps':0.0},
    'CCD (integrating)':{'nx':1024,'ny':1024,'pixel_um':13.5,'counting':False,'dark_cps':0.05},
}

MATERIAL_PRESETS={
 'Al':{'crystal_type':'fcc','a':4.046,'b':None,'c':None,'alpha':90,'beta':90,'gamma':90,
   'species':['Al'],'basis':[[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]],
   'species_per_site':['Al']*4,'space_group':'Fm-3m','xu_builtin':'Al','B_iso':{'Al':0.77},'formula':'Al'},
 'Cu':{'crystal_type':'fcc','a':3.615,'b':None,'c':None,'alpha':90,'beta':90,'gamma':90,
   'species':['Cu'],'basis':[[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]],
   'species_per_site':['Cu']*4,'space_group':'Fm-3m','xu_builtin':'Cu','B_iso':{'Cu':0.86},'formula':'Cu'},
 'Au':{'crystal_type':'fcc','a':4.078,'b':None,'c':None,'alpha':90,'beta':90,'gamma':90,
   'species':['Au'],'basis':[[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]],
   'species_per_site':['Au']*4,'space_group':'Fm-3m','xu_builtin':'Au','B_iso':{'Au':0.69},'formula':'Au'},
 'W':{'crystal_type':'bcc','a':3.165,'b':None,'c':None,'alpha':90,'beta':90,'gamma':90,
   'species':['W'],'basis':[[0,0,0],[.5,.5,.5]],
   'species_per_site':['W','W'],'space_group':'Im-3m','xu_builtin':'W','B_iso':{'W':0.28},'formula':'W'},
 'Fe':{'crystal_type':'bcc','a':2.867,'b':None,'c':None,'alpha':90,'beta':90,'gamma':90,
   'species':['Fe'],'basis':[[0,0,0],[.5,.5,.5]],
   'species_per_site':['Fe','Fe'],'space_group':'Im-3m','xu_builtin':'Fe','B_iso':{'Fe':0.35},'formula':'Fe'},
 'Si':{'crystal_type':'diamond','a':5.431,'b':None,'c':None,'alpha':90,'beta':90,'gamma':90,
   'species':['Si'],'basis':[[0,0,0],[.25,.25,.25],[.5,.5,0],[.75,.75,.25],[.5,0,.5],[.75,.25,.75],[0,.5,.5],[.25,.75,.75]],
   'species_per_site':['Si']*8,'space_group':'Fd-3m','xu_builtin':'Si','B_iso':{'Si':0.47},'formula':'Si'},
 'Ge':{'crystal_type':'diamond','a':5.658,'b':None,'c':None,'alpha':90,'beta':90,'gamma':90,
   'species':['Ge'],'basis':[[0,0,0],[.25,.25,.25],[.5,.5,0],[.75,.75,.25],[.5,0,.5],[.75,.25,.75],[0,.5,.5],[.25,.75,.75]],
   'species_per_site':['Ge']*8,'space_group':'Fd-3m','xu_builtin':None,'B_iso':{'Ge':0.57},'formula':'Ge'},
 'Pt':{'crystal_type':'fcc','a':3.924,'b':None,'c':None,'alpha':90,'beta':90,'gamma':90,
   'species':['Pt'],'basis':[[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]],
   'species_per_site':['Pt']*4,'space_group':'Fm-3m','xu_builtin':'Pt','B_iso':{'Pt':0.50},'formula':'Pt'},
 'SiC_3C':{'crystal_type':'custom','a':4.359,'b':None,'c':None,'alpha':90,'beta':90,'gamma':90,
   'species':['Si','C'],'basis':[[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5],[.25,.25,.25],[.75,.75,.25],[.75,.25,.75],[.25,.75,.75]],
   'species_per_site':['Si']*4+['C']*4,'space_group':'F-43m','xu_builtin':None,'B_iso':{'Si':0.35,'C':0.30},'formula':'3C-SiC'},
 'SiC_4H':{'crystal_type':'custom','a':3.073,'b':None,'c':10.053,'alpha':90,'beta':90,'gamma':120,
   'species':['Si','C'],'basis':[[0,0,0],[1/3,2/3,.25],[0,0,.5],[1/3,2/3,.75],[0,0,.1875],[1/3,2/3,.4375],[0,0,.6875],[1/3,2/3,.9375]],
   'species_per_site':['Si']*4+['C']*4,'space_group':'P6_3mc','xu_builtin':None,'B_iso':{'Si':0.35,'C':0.30},'formula':'4H-SiC'},
 'ZnO':{'crystal_type':'wurtzite','a':3.250,'b':None,'c':5.207,'alpha':90,'beta':90,'gamma':120,
   'species':['Zn','O'],'basis':[[1/3,2/3,0],[1/3,2/3,0.3825],[2/3,1/3,0.5],[2/3,1/3,0.8825]],
   'species_per_site':['Zn','O','Zn','O'],'space_group':'P6_3mc','xu_builtin':None,'B_iso':{'Zn':0.56,'O':0.70},'formula':'ZnO'},
 'GaN':{'crystal_type':'wurtzite','a':3.189,'b':None,'c':5.185,'alpha':90,'beta':90,'gamma':120,
   'species':['Ga','N'],'basis':[[1/3,2/3,0],[1/3,2/3,0.377],[2/3,1/3,0.5],[2/3,1/3,0.877]],
   'species_per_site':['Ga','N','Ga','N'],'space_group':'P6_3mc','xu_builtin':None,'B_iso':{'Ga':0.39,'N':0.55},'formula':'GaN'},
 'Te':{'crystal_type':'custom','a':4.458,'b':None,'c':5.927,'alpha':90,'beta':90,'gamma':120,
   'species':['Te'],'basis':[[0.2636,0,1/3],[0,0.2636,2/3],[0.7364,0.7364,0]],
   'species_per_site':['Te']*3,'space_group':'P3_121','xu_builtin':None,'B_iso':{'Te':1.20},'formula':'Te'},
 'Fe3GeTe2':{'crystal_type':'custom','a':3.991,'b':None,'c':16.333,'alpha':90,'beta':90,'gamma':120,
   'species':['Fe','Ge','Te'],'basis':[
     [0,0,0.6718],[0,0,0.3282],[0,0,0.1718],[0,0,0.8282],
     [1/3,2/3,0.25],[2/3,1/3,0.75],
     [1/3,2/3,0.75],[2/3,1/3,0.25],
     [1/3,2/3,0.40982],[2/3,1/3,0.90982],[2/3,1/3,0.59018],[1/3,2/3,0.09018]],
   'species_per_site':['Fe']*6+['Ge']*2+['Te']*4,'space_group':'P6_3/mmc','xu_builtin':None,
   'B_iso':{'Fe':.40,'Ge':.55,'Te':1.},'formula':'Fe3GeTe2'},
 'Fe5GeTe2':{'crystal_type':'custom','a':4.043,'b':None,'c':29.190,'alpha':90,'beta':90,'gamma':120,
   'species':['Fe','Ge','Te'],'basis':
     _6c_R3m(0.0327)+_3a_R3m()+_6c_R3m(0.0991)+_3_from_6c_R3m(0.0654)+_3_from_6c_R3m(0.1977)+_3_from_6c_R3m(0.1313),
   'species_per_site':['Fe']*15+['Ge']*3+['Te']*6,'space_group':'R3m','xu_builtin':None,
   'B_iso':{'Fe':.45,'Ge':.60,'Te':1.10},'formula':'Fe5GeTe2'},
}

def load_cif_as_preset(cif_path):

    s=PmgStructure.from_file(cif_path)
    sga=SpacegroupAnalyzer(s,symprec=0.1)
    sg_sym=sga.get_space_group_symbol()
    formula=s.composition.reduced_formula
    basis=[];species=[]
    for site in s:
        basis.append(list(site.frac_coords%1.0))
        species.append(site.species_string)
    unique_sp=list(dict.fromkeys(species))
    return {'crystal_type':'custom','a':round(s.lattice.a,4),'b':round(s.lattice.b,4),'c':round(s.lattice.c,4),
        'alpha':round(s.lattice.alpha,2),'beta':round(s.lattice.beta,2),'gamma':round(s.lattice.gamma,2),
        'species':unique_sp,'basis':basis,'species_per_site':species,
        'space_group':sg_sym,'xu_builtin':None,'B_iso':{sp:0.5 for sp in unique_sp},'formula':formula}

def default_shape_for_material(n):
    if n not in MATERIAL_PRESETS: return 'cube'
    m=MATERIAL_PRESETS[n];ct=m['crystal_type']
    if ct in('fcc','bcc','diamond'): return 'cube'
    if ct in('hcp','wurtzite') or m['gamma']==120: return 'hexagonal'
    return 'cube'
def compatible_shapes(n):
    base=['cube','rectangle','cylinder','sphere']
    ded=lambda L:list(dict.fromkeys(L))
    if n not in MATERIAL_PRESETS: return ded(base+['hexagonal']+facets.CUBIC_SHAPES+facets.HEX_SHAPES)
    m=MATERIAL_PRESETS[n];ct=m['crystal_type']
    if ct in('fcc','bcc','diamond'): return ded(base+facets.CUBIC_SHAPES)
    if ct in('hcp','wurtzite') or m['gamma']==120: return ['hexagonal','cylinder','sphere']+facets.HEX_SHAPES
    return ded(base+['hexagonal']+facets.CUBIC_SHAPES+facets.HEX_SHAPES)

def cells_for_size_nm(name,size_nm):

    c=BCDIConfig(name);M=c.lattice_vectors_cartesian;t=float(size_nm)*10.
    return tuple(max(1,int(round(t/np.linalg.norm(M[i])))) for i in range(3))
def find_preset(q):
    q=q.strip()
    if q in MATERIAL_PRESETS: return q
    for n,p in MATERIAL_PRESETS.items():
        if p.get('formula','').lower()==q.lower() or n.lower()==q.lower(): return n
    return None

class DislocationConfig:
    # b_vec, line_vec: Cartesian (A) in the crystal frame; when both are given they
    # replace dtype/line_dir/b_angstrom/b_edge/b_screw
    def __init__(self,dtype='edge',pos_frac=(.5,.5),line_dir='Z',b_angstrom=None,nu=.3,b_edge=None,b_screw=None,b_vec=None,line_vec=None):
        self.dtype=dtype;self.pos_frac=pos_frac;self.line_dir=line_dir;self.b_angstrom=b_angstrom;self.nu=nu;self.b_edge=b_edge;self.b_screw=b_screw
        self.b_vec=None if b_vec is None else np.asarray(b_vec,float);self.line_vec=None if line_vec is None else np.asarray(line_vec,float)

def _loop_normal(dl):
    v=getattr(dl,'normal_vec',None)
    if v is not None: return defects._unit(v)
    return {'X':np.array([1.,0,0]),'Y':np.array([0,1.,0]),'Z':np.array([0,0,1.])}[dl.normal]

class DislocationLoopConfig:
    def __init__(self,center_frac=(.5,.5,.5),radius_angstrom=20.,b_angstrom=None,
                 normal='Z',nu=.3,normal_vec=None):
        self.center_frac=center_frac;self.radius_angstrom=radius_angstrom
        self.b_angstrom=b_angstrom;self.normal=normal;self.nu=nu
        self.normal_vec=None if normal_vec is None else np.asarray(normal_vec,float)

class BCDIConfig:
    HC_KEV_ANG=12.3984
    def __init__(self,material_name='Al'):
        if material_name not in MATERIAL_PRESETS: raise ValueError(f"Unknown '{material_name}'")
        mat=MATERIAL_PRESETS[material_name]
        self.MATERIAL_NAME=material_name;self.CRYSTAL_TYPE=mat['crystal_type'];self.SPACE_GROUP=mat['space_group']
        self.LATTICE_A=mat['a'];self.LATTICE_B=mat.get('b') or mat['a'];self.LATTICE_C=mat.get('c') or mat['a']
        self.LATTICE_ALPHA=mat['alpha'];self.LATTICE_BETA=mat['beta'];self.LATTICE_GAMMA=mat['gamma']
        self.ATOMIC_SPECIES=mat['species']
        self.BASIS_COORDS=[[f%1.0 for f in pos] for pos in mat['basis']]
        self.SPECIES_PER_SITE=mat.get('species_per_site',mat['species']*len(mat['basis']))
        self.XU_BUILTIN=mat.get('xu_builtin');self.B_ISO=mat.get('B_iso',{})
        self.BEAM_ENERGY_KEV=10.;self.POLARIZATION_FACTOR=1.;self.BEAM_SIZE_UM=1.0
        self.SUPERCELL_MULT=(20,20,20);self.PARTICLE_SHAPE=default_shape_for_material(material_name)
        self.DISLOCATION=None;self.DISLOCATION_LOOP=None
        self.DETECTOR_PIXEL_UM=55.;self.SAMPLE_DETECTOR_DISTANCE_M=.5
        self.DETECTOR_NX=128;self.DETECTOR_NY=128
        self.ROCKING_STEPS=128;self.ROCKING_STEP_DEG=.00315
        self.SOURCE_SIZE_H_UM=300.;self.SOURCE_SIZE_V_UM=10.;self.SOURCE_DISTANCE_M=50.;self.MONOCHR_BANDWIDTH=1e-4
        self.STRAIN_TYPE='none';self.STRAIN_MAGNITUDE=1e-4;self.TARGET_OVERSAMPLING=5.;self.ANGULAR_OFFSET_DEG=0.0
        self.N_PHOTONS=1e9;self.PHOTON_MODE='total';self.SIM_GRID_MAX=192;self.WULFF_RATIO=1.15;self.Q_FRAME='lab';self.DET_COUNTING=True
        self.HKL_MAX_SEARCH=5;self.Q_MAX_INV_ANG=8.;self.TWO_THETA_MIN=10.;self.TWO_THETA_MAX=90.
        self.OUTPUT_DIR=Path('bcdi_output');self.OUTPUT_DIR.mkdir(exist_ok=True)
    @property
    def DETECTOR_N_PIXELS(self):
        """Side of the cubic FFT grid: the Bragg ROI cropped from the panel, as in a
        real analysis. DETECTOR_NX/NY describe the physical panel and are exported
        as metadata; they do not set the transform size (a 4 Mpixel panel would be
        a 2068^3 complex FFT)."""
        return int(self.SIM_GRID_MAX)
    @property
    def wavelength_angstrom(self): return self.HC_KEV_ANG/self.BEAM_ENERGY_KEV
    @property
    def lattice_vectors_cartesian(self):
        a,b,c=self.LATTICE_A,self.LATTICE_B,self.LATTICE_C
        al,be,ga=[np.radians(x) for x in(self.LATTICE_ALPHA,self.LATTICE_BETA,self.LATTICE_GAMMA)]
        a1=np.array([a,0.,0.]);a2=np.array([b*np.cos(ga),b*np.sin(ga),0.])
        cx=c*np.cos(be);cy=c*(np.cos(al)-np.cos(be)*np.cos(ga))/np.sin(ga);cz=np.sqrt(max(0.,c**2-cx**2-cy**2))
        return np.array([a1,a2,np.array([cx,cy,cz])])
    @property
    def reciprocal_lattice_vectors(self):
        M=self.lattice_vectors_cartesian;V=np.dot(M[0],np.cross(M[1],M[2]))
        return np.array([2*np.pi*np.cross(M[1],M[2])/V,2*np.pi*np.cross(M[2],M[0])/V,2*np.pi*np.cross(M[0],M[1])/V])
    @property
    def particle_size_angstrom(self):
        M=self.lattice_vectors_cartesian;nx,ny,nz=self.SUPERCELL_MULT;sc=np.array([nx*M[0],ny*M[1],nz*M[2]])
        c=np.array([i*sc[0]+j*sc[1]+k*sc[2] for i in(0,1) for j in(0,1) for k in(0,1)]);return c.max(0)-c.min(0)
    @property
    def particle_size_nm(self): return self.particle_size_angstrom/10.
    @property
    def unit_cell_volume_ang3(self):
        M=self.lattice_vectors_cartesian;return abs(np.dot(M[0],np.cross(M[1],M[2])))

class CrystalBuilder:
    def __init__(self,config):
        self.config=config;self.unit_cell=None;self.pmg_structure=None
        self.supercell_positions_ang=None;self.supercell_species=None;self._cell_indices=None;self._displacement_magnitudes=None;self._ideal=None;self._strain=None;self._defects=[]
    def build(self,progress_cb=None):
        cfg=self.config
        lat=Lattice(cfg.LATTICE_A,cfg.LATTICE_B,cfg.LATTICE_C,cfg.LATTICE_ALPHA,cfg.LATTICE_BETA,cfg.LATTICE_GAMMA)
        self.unit_cell=Structure(atoms=[Atom(cfg.SPECIES_PER_SITE[i],p) for i,p in enumerate(cfg.BASIS_COORDS)],lattice=lat)
        self.pmg_structure=PmgStructure(PmgLattice.from_parameters(cfg.LATTICE_A,cfg.LATTICE_B,cfg.LATTICE_C,cfg.LATTICE_ALPHA,cfg.LATTICE_BETA,cfg.LATTICE_GAMMA),cfg.SPECIES_PER_SITE,cfg.BASIS_COORDS)
        self._build_sc(progress_cb);return True
    def _build_sc(self,cb=None):
        cfg=self.config;nx,ny,nz=cfg.SUPERCELL_MULT;M=cfg.lattice_vectors_cartesian;nb=len(cfg.BASIS_COORDS)
        bc=np.array([np.array(f)[0]*M[0]+np.array(f)[1]*M[1]+np.array(f)[2]*M[2] for f in cfg.BASIS_COORDS])
        tot=nx*ny*nz;pos=np.empty((tot*nb,3),np.float64);sp=[];ci=[];k=0;d=0
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    off=ix*M[0]+iy*M[1]+iz*M[2]
                    for ib in range(nb): pos[k]=off+bc[ib];sp.append(cfg.SPECIES_PER_SITE[ib%len(cfg.SPECIES_PER_SITE)]);ci.append((ix,iy,iz));k+=1
                    d+=1
                    if cb and d%max(1,tot//50)==0: cb(int(100*d/tot))
        self.supercell_positions_ang=pos[:k];self.supercell_species=sp;self._cell_indices=ci;self._ideal=None;self._strain=None;self._displacement_magnitudes=None;self._defects=[]
        if cb: cb(100)
    def apply_shape_filter(self):
        cfg=self.config;s=cfg.PARTICLE_SHAPE
        if s in('cube','rectangle') or self.supercell_positions_ang is None: return
        p=self.supercell_positions_ang;M=cfg.lattice_vectors_cartesian;nx,ny,nz=cfg.SUPERCELL_MULT
        center=0.5*(nx*M[0]+ny*M[1]+nz*M[2]);r=p-center
        Lx=np.linalg.norm(nx*M[0]);Ly=np.linalg.norm(ny*M[1]);Lz=np.linalg.norm(nz*M[2]);R_xy=0.47*min(Lx,Ly)
        if s=='cylinder': mask=(r[:,0]**2+r[:,1]**2)<=R_xy**2
        elif s=='sphere': R=0.47*min(Lx,Ly,Lz);mask=(r**2).sum(1)<=R**2
        elif s=='hexagonal':
            s3=np.sqrt(3.)/2.;mask=np.maximum(np.abs(r[:,0]),np.maximum(np.abs(.5*r[:,0]+s3*r[:,1]),np.abs(.5*r[:,0]-s3*r[:,1])))<=R_xy
        elif s in facets.SHAPES:
            Nn,Dd=facets.normals(s,cfg.reciprocal_lattice_vectors,cfg.WULFF_RATIO)
            R=facets.scale_to_size(Nn,Dd,0.94*min(Lx,Ly,Lz));mask=facets.mask(p,center,Nn,Dd,R)
        else: return
        self.supercell_positions_ang=p[mask];self.supercell_species=[sv for sv,m in zip(self.supercell_species,mask) if m]
        if self._ideal is not None: self._ideal=self._ideal[mask];self._strain=None
        if self._displacement_magnitudes is not None: self._displacement_magnitudes=self._displacement_magnitudes[mask]
        if self._cell_indices: self._cell_indices=[c for c,m in zip(self._cell_indices,mask) if m]
    def apply_dislocation_displacement(self):
        dc=self.config.DISLOCATION
        if dc is None or self.supercell_positions_ang is None: return
        if self._ideal is None: self._ideal=self.supercell_positions_ang.copy()
        pos=self.supercell_positions_ang.copy()
        center=(pos.max(0)+pos.min(0))/2.;ext=pos.max(0)-pos.min(0)+1e-10
        bv,xi=defects.dislocation_vectors(dc,self.config);o=defects.dislocation_origin(dc,center,ext,bv,xi)
        u=defects.dislocation_displacement(pos[:,0],pos[:,1],pos[:,2],bv,xi,o,dc.nu)
        for i in range(3): pos[:,i]+=u[i]
        self._defects.append(dict(kind='line',o=np.asarray(o,float),xi=defects._unit(xi),b=np.asarray(bv,float)))
        self.supercell_positions_ang=pos;self._displacement_magnitudes=np.linalg.norm(pos-self._ideal,axis=1);self._strain=None
    def apply_dislocation_loop(self):
        # prismatic loop, solid-angle term of the Burgers formula: u = (b/4pi)*Omega*n
        dl=self.config.DISLOCATION_LOOP
        if dl is None or self.supercell_positions_ang is None: return
        if self._ideal is None: self._ideal=self.supercell_positions_ang.copy()
        pos=self.supercell_positions_ang.copy()
        center=(pos.max(0)+pos.min(0))/2.;ext=pos.max(0)-pos.min(0)+1e-10
        b=dl.b_angstrom if dl.b_angstrom else self.config.LATTICE_A
        c=center+(np.asarray(dl.center_frac,float)-0.5)*ext;n=_loop_normal(dl)
        u_mag=b/(4*np.pi)*defects.loop_solid_angle(pos[:,0],pos[:,1],pos[:,2],c,n,dl.radius_angstrom)
        for i in range(3): pos[:,i]+=u_mag*n[i]
        self._defects.append(dict(kind='loop',c=np.asarray(c,float),n=np.asarray(n,float),R=float(dl.radius_angstrom),b=b*np.asarray(n,float)))
        self.supercell_positions_ang=pos;self._displacement_magnitudes=np.linalg.norm(pos-self._ideal,axis=1);self._strain=None
    def local_strain(self,k=12):
        # RMS change of the sorted k nearest-neighbour distances against the ideal lattice
        if self._ideal is None or self.supercell_positions_ang is None: return None
        if self._strain is None:
            from scipy.spatial import cKDTree
            k=min(k,len(self._ideal)-1)
            if k<1: return None
            d0=cKDTree(self._ideal).query(self._ideal,k+1)[0][:,1:]
            d1=cKDTree(self.supercell_positions_ang).query(self.supercell_positions_ang,k+1)[0][:,1:]
            self._strain=np.sqrt(np.mean((d1/np.maximum(d0,1e-9)-1.)**2,axis=1)).astype(np.float32)
        return self._strain
    def get_pmg_structure(self):
        if self.pmg_structure is None: self.build()
        return self.pmg_structure
    def lattice_index(self,max_atoms=50000):
        if self.supercell_positions_ang is None: return None
        n=len(self.supercell_positions_ang)
        if n<=max_atoms: return np.arange(n)
        cfg=self.config;nx,ny,nz=cfg.SUPERCELL_MULT;nb=len(cfg.BASIS_COORDS)
        n_cells_target=max(1,max_atoms//nb);ratio=(nx*ny*nz/n_cells_target)**(1./3.)
        sx=max(1,int(round(ratio)));sy=max(1,int(round(ratio)));sz=max(1,int(round(ratio)))
        if nx<ny*0.3: sx=1
        if ny<nx*0.3: sy=1
        if nz<nx*0.3 or nz<ny*0.3: sz=1
        if self._cell_indices:
            keep=set()
            for ix in range(0,nx,sx):
                for iy in range(0,ny,sy):
                    for iz in range(0,nz,sz): keep.add((ix,iy,iz))
            return np.nonzero(np.array([c in keep for c in self._cell_indices]))[0]
        return np.arange(0,n,max(1,n//max_atoms))
    def get_lattice_atoms(self,max_atoms=50000):
        idx=self.lattice_index(max_atoms)
        if idx is None: return None,None,None
        p=self.supercell_positions_ang;s=self.supercell_species;disp=self._displacement_magnitudes
        if len(idx)==len(p): return p,s,disp
        return p[idx],[s[i] for i in idx],(disp[idx] if disp is not None else None)

class ReflectionCalculator:
    def __init__(self,config,builder):
        self.config=config;self.builder=builder;self.crystal_xu=None;self.reflections_df=None
        if _HAS_XU and config.XU_BUILTIN:
            try: self.crystal_xu=getattr(xu.materials,config.XU_BUILTIN)
            except: pass
    def _d(self,h,k,l):
        c=self.config;a,b,cc=c.LATTICE_A,c.LATTICE_B,c.LATTICE_C;V=c.unit_cell_volume_ang3
        al,be,ga=[np.radians(x) for x in(c.LATTICE_ALPHA,c.LATTICE_BETA,c.LATTICE_GAMMA)]
        ca,cb,cg=np.cos(al),np.cos(be),np.cos(ga);sa,sb,sg=np.sin(al),np.sin(be),np.sin(ga)
        id2=(1./V**2)*(h**2*b**2*cc**2*sa**2+k**2*a**2*cc**2*sb**2+l**2*a**2*b**2*sg**2+2*h*k*a*b*cc**2*(ca*cb-cg)+2*k*l*a**2*b*cc*(cb*cg-ca)+2*h*l*a*b**2*cc*(ca*cg-cb))
        return 1./np.sqrt(id2) if id2>0 else None
    def _F(self,h,k,l,eV,stol):
        c=self.config;F=0j
        for i,pos in enumerate(c.BASIS_COORDS):
            sp=c.SPECIES_PER_SITE[i]
            from pymatgen.core.periodic_table import Element as PE
            try: Z=PE(sp).Z
            except: Z=1
            f0=float(Z)
            if _HAS_XU:
                try: v=xu.math.fatomic(Z,stol);f0=float(v[0]) if hasattr(v,'__len__') and len(v)>0 else float(v)
                except: pass
                try:
                    fp,fpp=xu.math.fatomic_dispersion(sp,eV)
                    if hasattr(fp,'__len__'):fp,fpp=float(fp[0]),float(fpp[0])
                    ft=f0+fp+1j*fpp
                except: ft=f0+0j
            else: ft=f0+0j
            ft*=np.exp(-c.B_ISO.get(sp,0.)*stol**2);F+=ft*np.exp(1j*2*np.pi*(h*pos[0]+k*pos[1]+l*pos[2]))
        return F
    def _lp(self,tr):
        P=self.config.POLARIZATION_FACTOR;tt=2.*tr;return(P*np.cos(tt)**2+(1.-P))/(np.sin(tr)**2*np.cos(tr)+1e-12)
    def _fk(self,hkl,ops):
        eq=set()
        for m in ops: he=tuple(int(round(x)) for x in m@hkl);eq.add(he);eq.add(tuple(-x for x in he))
        return frozenset(eq)
    def calculate(self):
        c=self.config;lam=c.wavelength_angstrom;eV=c.BEAM_ENERGY_KEV*1e3;rows=[]
        qm=min(c.Q_MAX_INV_ANG,4.*np.pi*np.sin(np.radians(c.TWO_THETA_MAX/2.))/lam)
        # h_i = G.a_i/2pi, so |h_i| <= qm*|a_i|/2pi is exact. One limit per axis: a
        # single number loses every high-l reflection when c is long (hexagonal).
        lim=[max(int(np.floor(qm*x/(2.*np.pi))),c.HKL_MAX_SEARCH) for x in np.linalg.norm(c.lattice_vectors_cartesian,axis=1)]
        try:
            # Miller indices are covariant: a symmetry op acts as R^-T, not R. In
            # fractional axes R is not orthogonal for hexagonal cells, so R@hkl
            # merges inequivalent reflections and the unique filter then drops them.
            sga=SpacegroupAnalyzer(self.builder.get_pmg_structure())
            ops=[np.linalg.inv(o.rotation_matrix).T for o in sga.get_symmetry_operations()]
        except: ops=None
        seen=set()
        for h in range(-lim[0],lim[0]+1):
            for k in range(-lim[1],lim[1]+1):
                for l in range(-lim[2],lim[2]+1):
                    if h==k==l==0: continue
                    d=self._d(h,k,l)
                    if d is None or d<=0: continue
                    sa=lam/(2.*d)
                    if abs(sa)>=1.: continue
                    tt=2.*np.degrees(np.arcsin(sa));tr=np.radians(tt/2.)
                    if not(c.TWO_THETA_MIN<=tt<=c.TWO_THETA_MAX): continue
                    q=4.*np.pi*np.sin(tr)/lam
                    if q>c.Q_MAX_INV_ANG: continue
                    stol=np.sin(tr)/lam;F=self._F(h,k,l,eV,stol);Fa=np.abs(F);F2=Fa**2
                    if F2<1e-4: continue
                    LP=self._lp(tr)
                    if ops is not None:
                        fk=self._fk(np.array([h,k,l]),ops);iu=fk not in seen
                        if iu: seen.add(fk)
                    else: fk=frozenset({(h,k,l),(-h,-k,-l)});iu=(h>=0)and(h>=k)and(k>=l)and(l>=0)
                    rows.append({'hkl':(h,k,l),'hkl_str':f'({h} {k} {l})','d_Ang':round(d,4),'2theta':round(tt,4),'theta_B':round(tt/2.,4),'q_Ang':round(q,4),'|F|':round(Fa,3),'F_sq':round(F2,2),'LP':round(LP,4),'unique':iu,
                                 '_d':d,'_tt':tt,'_q':q,'_F2':F2,'_LP':LP,'_cls':fk})
        df=pd.DataFrame(rows).sort_values('q_Ang').reset_index(drop=True)
        df=df[df['unique']].copy().reset_index(drop=True)
        df['I_rel']=df['F_sq']*df['LP'];mx=df['I_rel'].max() if len(df) else 1.
        df['I_norm']=(df['I_rel']/mx) if mx>0 else 0.;df=df.sort_values('I_norm',ascending=False).reset_index(drop=True);df['BCDI_flag']=df['I_norm']>=0.3
        # label each family by its tidiest member: fewest negative indices, then largest
        def _can(f): return min(f,key=lambda t:(sum(1 for x in t if x<0),-t[0],-t[1],-t[2]))
        df['hkl_canonical']=df['_cls'].apply(_can);df['hkl_display']=df['hkl_canonical'].apply(lambda t:f'({t[0]} {t[1]} {t[2]})')
        self.reflections_df=df;return df
    def select_reflection(self,hkl=None):
        if self.reflections_df is None: self.calculate()
        df=self.reflections_df
        if hkl is None: cands=df[df['BCDI_flag']];sel=cands.iloc[0] if len(cands) else df.iloc[0]
        else:
            h,k,l=hkl;m=pd.DataFrame()
            for th,tk,tl in[(h,k,l),(-h,-k,-l)]:
                ts=f'({th} {tk} {tl})';m=df[df['hkl_str']==ts]
                if len(m): break
            if len(m)==0:
                for th,tk,tl in[(h,k,l),(-h,-k,-l)]:
                    ts=f'({th} {tk} {tl})';m=df[df['hkl_display']==ts]
                    if len(m): break
            if len(m)==0:
                t=(int(h),int(k),int(l));m=df[df['_cls'].apply(lambda f:t in f)]
            if len(m)==0: raise ValueError(f'Reflection ({h} {k} {l}) not found')
            sel=m.iloc[0]
        # 'hkl' is the reflection asked for (it sets the direction of G), 'hkl_rep' the stored
        # family member; |F| is for the requested hkl, as Bijvoet pairs differ (f'')
        req=tuple(int(x) for x in (hkl if hkl is not None else sel.get('hkl_canonical',sel['hkl'])))
        c=self.config;stol=np.sin(np.radians(sel['_tt']/2.))/c.wavelength_angstrom
        F2=float(np.abs(self._F(req[0],req[1],req[2],c.BEAM_ENERGY_KEV*1e3,stol))**2)
        G=defects.g_vector(c,req)
        # full-precision values; the rounded columns are for display only
        return{'hkl':req,'hkl_rep':tuple(int(x) for x in sel['hkl']),'hkl_str':f'({req[0]} {req[1]} {req[2]})',
               'hkl_family':sel.get('hkl_display',sel['hkl_str']),'hkl_raw':sel['hkl_str'],
               'd_hkl':float(sel['_d']),'theta_B_rad':np.radians(sel['_tt']/2.),'two_theta_rad':np.radians(sel['_tt']),
               'q_magnitude':float(np.linalg.norm(G)),'G_vector':G,'F_squared':F2,'LP_factor':float(sel['_LP']),
               'intensity_norm':float(sel['I_norm'])}

class BCDISimulator:
    def __init__(self,config,reflection,crystal_builder=None):
        self.config=config;self.reflection=reflection;self.builder=crystal_builder
        self.diff_volume=None;self.q_grids=None;self.coherence={}
    def _coh(self):
        c=self.config;lam=c.wavelength_angstrom;RA=c.SOURCE_DISTANCE_M*1e10;sh=c.SOURCE_SIZE_H_UM*1e4;sv=c.SOURCE_SIZE_V_UM*1e4
        return(lam*RA/(2*np.pi*sh) if sh>0 else np.inf,lam*RA/(2*np.pi*sv) if sv>0 else np.inf,lam/(2*c.MONOCHR_BANDWIDTH) if c.MONOCHR_BANDWIDTH>0 else np.inf)
    def _pc(self,vol,dx,dy,dz):
        from scipy.ndimage import gaussian_filter;c=self.config;k0=2*np.pi/c.wavelength_angstrom;RA=c.SOURCE_DISTANCE_M*1e10
        sx=k0*(c.SOURCE_SIZE_H_UM*1e4)/RA/dx if dx>0 and RA>0 else 0.;sy=k0*(c.SOURCE_SIZE_V_UM*1e4)/RA/dy if dy>0 and RA>0 else 0.;sz=k0*c.MONOCHR_BANDWIDTH/dz if dz>0 else 0.
        if max(sx,sy,sz)<.1: return vol
        return gaussian_filter(vol.astype(np.float64),sigma=[sx,sy,sz]).astype(np.float32)
    def _G(self):
        G=self.reflection.get('G_vector')
        return np.asarray(G if G is not None else defects.g_vector(self.config,self.reflection['hkl']),float)
    @staticmethod
    def _axis(N,L):
        # DFT-consistent sampling: step L/N, zero at index N//2 (the ifftshift origin)
        return ((np.arange(N)-N//2)*(L/N)).astype(np.float32)
    def _displacement(self,N,tA,OS):
        # phase of the object, PHASE_SIGN*G.u(r), with G = h b1 + k b2 + l b3 in the crystal frame
        cfg=self.config;G=self._G();sg=defects.PHASE_SIGN;ext=tA*OS
        X,Y,Z=np.meshgrid(*[self._axis(N,ext[i]) for i in range(3)],indexing='ij')
        phase=np.zeros((N,N,N),np.float32);eps=cfg.STRAIN_MAGNITUDE;st=cfg.STRAIN_TYPE
        Gx,Gy,Gz=(float(v) for v in G)
        if st=='radial_gradient':
            # u(r) = eps*(|r|/R)*r with R half the mean particle size
            R=0.5*float(np.mean(tA))
            phase+=sg*eps/R*np.sqrt(X**2+Y**2+Z**2)*(Gx*X+Gy*Y+Gz*Z)
        elif st in('screw_dislocation','edge_dislocation'):
            # screw along z through the centre, b = shortest lattice translation along z
            bz=defects.shortest_along(cfg,[0,0,1]) or cfg.LATTICE_A
            phase+=sg*Gz*(bz/(2*np.pi))*np.arctan2(Y,X)
        elif st=='random':
            # smooth random vector displacement, |u| up to eps*R
            from scipy.ndimage import gaussian_filter as gf
            rng=np.random.default_rng(getattr(cfg,'STRAIN_SEED',42));R=0.5*float(np.mean(tA))
            for g in(Gx,Gy,Gz):
                w=gf(rng.standard_normal((N,N,N)).astype(np.float32),sigma=N/8);w/=np.abs(w).max()+1e-12
                phase+=np.float32(sg*g*eps*R)*w
        dc=cfg.DISLOCATION
        if dc is not None:
            bv,xi=defects.dislocation_vectors(dc,cfg);o=defects.dislocation_origin(dc,np.zeros(3),tA,bv,xi)
            u=defects.dislocation_displacement(X,Y,Z,bv,xi,o,dc.nu)
            phase+=sg*(Gx*u[0]+Gy*u[1]+Gz*u[2])
        dl=cfg.DISLOCATION_LOOP
        if dl is not None:
            b=dl.b_angstrom if dl.b_angstrom else cfg.LATTICE_A;n=_loop_normal(dl)
            c=(np.asarray(dl.center_frac,float)-0.5)*tA
            phase+=sg*float(G@n)*(b/(4*np.pi))*defects.loop_solid_angle(X,Y,Z,c,n,dl.radius_angstrom)
        return phase.astype(np.float32)
    def _sup(self,N,OS):
        h=.5/OS;x=self._axis(N,1.);X,Y,Z=np.meshgrid(x,x,x,indexing='ij');s=self.config.PARTICLE_SHAPE
        if s=='cylinder': return(np.sqrt(X**2+Y**2)<=h)&(np.abs(Z)<=h)
        if s=='sphere': return np.sqrt(X**2+Y**2+Z**2)<=h
        if s=='hexagonal':
            s3=np.sqrt(3.)/2.;return(np.maximum(np.abs(X),np.maximum(np.abs(.5*X+s3*Y),np.abs(.5*X-s3*Y)))<=h)&(np.abs(Z)<=h)
        if s in facets.SHAPES:
            Nn,Dd=facets.normals(s,self.config.reciprocal_lattice_vectors,self.config.WULFF_RATIO)
            return facets.grid_mask(X,Y,Z,Nn,Dd,facets.scale_to_size(Nn,Dd,2*h))
        return(np.abs(X)<=h)&(np.abs(Y)<=h)&(np.abs(Z)<=h)
    def simulate(self,progress_cb=None):
        c=self.config;N=c.DETECTOR_N_PIXELS;tA=c.particle_size_angstrom;F2=self.reflection['F_squared'];Vc=c.unit_cell_volume_ang3;LP=self.reflection['LP_factor'];OS=c.TARGET_OVERSAMPLING
        dqx=(2*np.pi/tA[0])/OS;dqy=(2*np.pi/tA[1])/OS;dqz=(2*np.pi/tA[2])/OS
        qx=(np.arange(N)-N//2).astype(np.float32)*dqx;qy=(np.arange(N)-N//2).astype(np.float32)*dqy;qz=(np.arange(N)-N//2).astype(np.float32)*dqz
        nb=c.PARTICLE_SHAPE not in('cube','rectangle');has_d=c.STRAIN_TYPE!='none' or c.DISLOCATION is not None or c.DISLOCATION_LOOP is not None
        if progress_cb: progress_cb(10)
        if has_d or nb:
            sup=self._sup(N,OS).astype(np.float32);ph=self._displacement(N,tA,OS);psi=sup*np.exp(1j*ph)
            if progress_cb: progress_cb(40)
            # Apply angular offset as phase ramp (shifts Bragg peak off-center)
            if abs(c.ANGULAR_OFFSET_DEG)>1e-6:
                delta_th=np.radians(c.ANGULAR_OFFSET_DEG/2.)
                delta_q=(4*np.pi/c.wavelength_angstrom)*np.cos(self.reflection['theta_B_rad'])*delta_th
                # Phase ramp along first spatial axis
                rx=self._axis(N,tA[0]*OS)
                phase_ramp=np.exp(1j*delta_q*rx)[:,None,None]
                psi=psi*phase_ramp
            pq=np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(psi)))
            if progress_cb: progress_cb(70)
            dV=(OS*tA[0]/N)*(OS*tA[1]/N)*(OS*tA[2]/N);diff=(LP*F2/Vc**2)*dV**2*np.abs(pq)**2
        else:
            # For angular offset, shift the q-grid center
            qx_off=qx.copy()
            if abs(c.ANGULAR_OFFSET_DEG)>1e-6:
                delta_th=np.radians(c.ANGULAR_OFFSET_DEG/2.)
                delta_q=(4*np.pi/c.wavelength_angstrom)*np.cos(self.reflection['theta_B_rad'])*delta_th
                qx_off=qx-delta_q
            sx=np.sinc(qx_off*tA[0]/(2*np.pi)).astype(np.float32);sy=np.sinc(qy*tA[1]/(2*np.pi)).astype(np.float32)
            sz=np.sinc(qz*tA[2]/(2*np.pi)).astype(np.float32);Vp=tA[0]*tA[1]*tA[2];pf=LP*F2/Vc**2*Vp**2
            diff=pf*(sx**2)[:,None,None]*(sy**2)[None,:,None]*(sz**2)[None,None,:]
            if progress_cb: progress_cb(70)
        diff=self._pc(diff.astype(np.float32),dqx,dqy,dqz)
        if progress_cb: progress_cb(95)
        self.diff_volume=diff.astype(np.float32);self.q_grids={'qx':qx,'qy':qy,'qz':qz}
        xh,xv,xl=self._coh();self.coherence={'xi_h_A':xh,'xi_v_A':xv,'xi_l_A':xl}
        if progress_cb: progress_cb(100)
        return diff,self.q_grids

def add_experimental_noise(vol,n_photons=None,photon_mode='total',poisson=True,air_scatter=0,
                           readout_noise=0,dark_cps=0,exposure_s=1.,dead_pixels_frac=0,
                           hot_pixels_frac=0,counting=True,seed=42,dead_time_s=0.):
    # dead_time_s > 0: paralysable counter with exposure exposure_s, applied to the
    # expected counts before the Poisson draw (needs a photon budget to set the rate)
    rng=np.random.default_rng(seed);out=np.asarray(vol,np.float64)
    if air_scatter>0:
        N=out.shape[0];c=N//2;r0=max(1,N//4);x=np.arange(N)-c;QX,QY,QZ=np.meshgrid(x,x,x,indexing='ij')
        rn=(QX**2+QY**2+QZ**2)/(r0**2+1e-10);out=out+max(1.,out.max())*air_scatter*1e-6/(1.+rn**2)
    dt=dead_time_s and dead_time_s>0 and n_photons and n_photons>0
    if n_photons and n_photons>0:
        out=ortho.apply_photons(out,n_photons,photon_mode,poisson=poisson and not dt,seed=seed).astype(np.float64)
        if dt:
            out=ortho.apply_dead_time(out,dead_time_s,exposure_s)
            if poisson: out=rng.poisson(np.clip(out,0,1e15)).astype(np.float64)
    elif poisson:
        sc=1e6/max(1,out.max());out=rng.poisson(np.clip(out*sc,0,1e12)).astype(np.float64)/sc
    return ortho.detector_noise(out,dark_cps=dark_cps,exposure_s=exposure_s,
                                readout_e=0. if counting else readout_noise,
                                dead_frac=dead_pixels_frac,hot_frac=hot_pixels_frac,seed=seed)

def q_sampling(cfg,theta_B_rad=None):
    k=2*np.pi/cfg.wavelength_angstrom
    dq_sim=(2*np.pi/cfg.particle_size_angstrom[0])/cfg.TARGET_OVERSAMPLING
    dq_pix=k*(cfg.DETECTOR_PIXEL_UM*1e-6)/cfg.SAMPLE_DETECTOR_DISTANCE_M
    return dq_sim,dq_pix,(2*np.pi/cfg.particle_size_angstrom[0])/dq_pix

def offset_report(cfg,theta_B_rad,d2th_deg):
    dq=(4*np.pi/cfg.wavelength_angstrom)*np.cos(theta_B_rad)*np.radians(d2th_deg/2.)
    ds,dp,_=q_sampling(cfg)
    N=cfg.DETECTOR_N_PIXELS
    return dq,dq/ds,dq/dp,abs(dq/ds)>N/2

def to_frame(sim,frame='lab',vol=None):
    v=sim.diff_volume if vol is None else vol
    if frame!='det': return v,'sample / lab frame (orthogonal q)'
    c=sim.config;tt=np.degrees(sim.reflection['two_theta_rad'])
    M,_=ortho.det_matrix(c.wavelength_angstrom,tt,c.DETECTOR_PIXEL_UM,
                         c.SAMPLE_DETECTOR_DISTANCE_M,c.ROCKING_STEP_DEG)
    return ortho.lab_to_det(v,sim.q_grids,M,order=3),f'detector frame (raw grid, skew={ortho.skew(M):.3f})'

def export_crop(N,size):
    M=N if not size or int(size)>=N else int(size);c=N//2
    return M,slice(c-M//2,c-M//2+M)

def band_limited_truth(sim,M):
    # the object the M^3 q-box can resolve: FT of the simulated object cut to the exported box
    cfg=sim.config;OS=cfg.TARGET_OVERSAMPLING;tA=cfg.particle_size_angstrom;N=sim.diff_volume.shape[0];_,sl=export_crop(N,M)
    psi=(sim._sup(N,OS)*np.exp(1j*sim._displacement(N,tA,OS))).astype(np.complex64)
    F=np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(psi)))[sl,sl,sl];del psi
    b=np.fft.fftshift(np.fft.ifftn(np.fft.ifftshift(F)))*(M/N)**3
    return np.stack([b.real,b.imag]).astype(np.float16)

def ground_truth(sim,M):
    cfg=sim.config;OS=cfg.TARGET_OVERSAMPLING;tA=cfg.particle_size_angstrom;N=sim.diff_volume.shape[0]
    if cfg.STRAIN_TYPE=='random' and M!=N:
        # the random field is drawn on the simulation grid
        i=np.clip(np.rint(N//2+(np.arange(M)-M//2)*N/M).astype(int),0,N-1);ix=np.ix_(i,i,i)
        sup=sim._sup(N,OS)[ix];ph=sim._displacement(N,tA,OS)[ix]
    else:
        sup=sim._sup(M,OS);ph=sim._displacement(M,tA,OS)
    return sup.astype(np.uint8),(ph*sup).astype(np.float32)

def export_measurement(sim,refl,cfg,filepath,noise_opts=None,size=64):
    # noise as displayed, then the central q-box: q step and oversampling kept, voxel tA*OS/size
    vol=sim.diff_volume.copy()
    if noise_opts: vol=add_experimental_noise(vol,**noise_opts)
    N=vol.shape[0];M,sl=export_crop(N,size);vol=np.ascontiguousarray(vol[sl,sl,sl],np.float32)
    sup,ph=ground_truth(sim,M);G=np.asarray(refl.get('G_vector',defects.g_vector(cfg,refl['hkl'])),float)
    data={'diffraction_volume':vol,'qx':sim.q_grids['qx'][sl],'qy':sim.q_grids['qy'][sl],'qz':sim.q_grids['qz'][sl],
          'phase_true':ph,'support':sup,**({'object_bandlimited':band_limited_truth(sim,M)} if M<N else {}),
          'hkl':np.array(refl['hkl']),'G_vector':G,
          'phase_sign':defects.PHASE_SIGN,'d_hkl':refl['d_hkl'],'two_theta':np.degrees(refl['two_theta_rad']),
          'energy_keV':cfg.BEAM_ENERGY_KEV,'wavelength_A':cfg.wavelength_angstrom,
          'material':cfg.MATERIAL_NAME,'space_group':cfg.SPACE_GROUP,
          'lattice_a':cfg.LATTICE_A,'lattice_b':cfg.LATTICE_B,'lattice_c':cfg.LATTICE_C,
          'detector_distance_m':cfg.SAMPLE_DETECTOR_DISTANCE_M,'pixel_size_um':cfg.DETECTOR_PIXEL_UM,
          'detector_nx':cfg.DETECTOR_NX,'detector_ny':cfg.DETECTOR_NY,
          'rocking_step_deg':cfg.ROCKING_STEP_DEG,'rocking_steps':cfg.ROCKING_STEPS,
          'beam_size_um':cfg.BEAM_SIZE_UM,'oversampling':cfg.TARGET_OVERSAMPLING,
          'n_photons':getattr(cfg,'N_PHOTONS',0),'photon_mode':getattr(cfg,'PHOTON_MODE','total'),
          'q_frame':'lab','detector_counting':getattr(cfg,'DET_COUNTING',True),
          'particle_size_nm':cfg.particle_size_nm,'simulation_grid':N,'source':'CDI-St simulation',
          'voxel_size_nm':np.asarray(cfg.particle_size_angstrom*cfg.TARGET_OVERSAMPLING/M/10.,np.float32)}
    if filepath.endswith('.h5') or filepath.endswith('.hdf5'):
        import h5py
        with h5py.File(filepath,'w') as f:
            for k,v in data.items():
                if isinstance(v,str): f.attrs[k]=v
                elif isinstance(v,(int,float,np.floating,np.integer)): f.attrs[k]=v
                else: f.create_dataset(k,data=v,compression='gzip',shuffle=True) if np.ndim(v)>=2 else f.create_dataset(k,data=v)
    else:
        np.savez_compressed(filepath,**{k:(v if not isinstance(v,str) else np.array(v)) for k,v in data.items()})
    return filepath

# ---- Plotly helpers (unchanged from v5.9) ----
_SL='<div id="ctrl" style="position:fixed;bottom:16px;right:16px;z-index:9999;background:rgba(13,14,18,.93);border:1px solid rgba(255,255,255,.13);border-radius:10px;padding:12px 16px;min-width:240px;font-family:Consolas,monospace;font-size:11px;color:#c0c4cc;backdrop-filter:blur(8px);box-shadow:0 4px 28px rgba(0,0,0,.55);user-select:none">'
def _hdr(title):
    # panel title with a button that folds the controls away and back
    return (f'<div style="display:flex;align-items:center;justify-content:space-between;gap:12px">'
            f'<span style="font-size:12px;font-weight:700;color:#4f98a3">{title}</span>'
            '<button id="ctrlTgl" title="Hide the controls" onclick="cdiTgl()" style="background:transparent;'
            'border:1px solid rgba(255,255,255,.25);color:#c0c4cc;border-radius:4px;width:22px;height:20px;'
            'cursor:pointer;font:700 13px Consolas,monospace;line-height:16px;padding:0">&minus;</button></div>'
            '<script>window.cdiTgl=function(){var b=document.getElementById("ctrlBody"),t=document.getElementById("ctrlTgl"),'
            'c=document.getElementById("ctrl"),h=b.style.display=="none";b.style.display=h?"block":"none";'
            't.innerHTML=h?"&minus;":"+";t.title=h?"Hide the controls":"Show the controls";'
            'c.style.minWidth=h?"240px":"0";c.style.padding=h?"12px 16px":"6px 10px"};</script>'
            '<div id="ctrlBody" style="margin-top:10px">')
_DONE="if(window.cdiDone)window.cdiDone();"
def _sr(label,sid,mn,mx,val,step,jsfn,unit='%'):
    return f'<div style="margin-bottom:6px"><span style="display:inline-block;width:100px">{label}</span><input type="range" id="{sid}" min="{mn}" max="{mx}" value="{val}" step="{step}" style="width:95px;accent-color:#4f98a3" oninput="{jsfn}(this.value)"><span id="{sid}V" style="width:38px;display:inline-block;text-align:right">{val}{unit}</span></div>'


def _loading_html(title="Rendering 3D..."):

    return _th.c(f'''<div id="loadOvr" style="position:fixed;top:0;left:0;width:100%;height:100%;background:#0d0e12;z-index:99999;display:flex;align-items:center;justify-content:center;flex-direction:column"><div style="color:#4f98a3;font-size:16px;font-weight:700;margin-bottom:20px">{title}</div><div style="width:220px;height:6px;background:#161b22;border-radius:3px;overflow:hidden"><div id="loadBar" style="width:0%;height:100%;background:#4f98a3;border-radius:3px;transition:width 0.3s"></div></div><div id="loadPct" style="color:#8b949e;font-size:11px;margin-top:8px">0%</div></div><script>(function(){{var b=document.getElementById("loadBar"),t=document.getElementById("loadPct"),o=document.getElementById("loadOvr"),p=0;var iv=setInterval(function(){{p=Math.min(p+2+Math.random()*4,90);b.style.width=p+"%";t.innerText=Math.round(p)+"%"}},200);function done(){{if(o.style.display=="none")return;clearInterval(iv);b.style.width="100%";t.innerText="100%";setTimeout(function(){{o.style.opacity="0";o.style.transition="opacity 0.3s";setTimeout(function(){{o.style.display="none"}},350)}},200)}};window.cdiDone=done;setTimeout(done,20000)}})();</script>''')

def lattice_html_with_controls(builder,max_atoms=50000,atom_size=3,show_bonds=False,show_strain=False,show_dislocation=False):
    import plotly.graph_objects as go
    idx=builder.lattice_index(max_atoms)
    pos,sp,disp=builder.get_lattice_atoms(max_atoms)
    if pos is None: return None
    CPK={'Al':'#A8A8A8','Cu':'#FF8C00','Au':'#FFD700','W':'#66CCFF','Fe':'#E87060','Si':'#F0C050','Ge':'#99CC66','Te':'#CC77CC','Ga':'#C8A0A0','N':'#5070F8','Zn':'#8080C0','O':'#FF4040','Pt':'#D0D0F0','C':'#808080'}
    sa=np.array(sp);traces=[];nat=0;dv=None
    eps=builder.local_strain() if (show_strain or show_dislocation) else None
    if eps is not None and float(eps.max())>1e-6:
        # opaque: plotly blends translucent markers unsorted (grey veil, core lost on rotation)
        e=np.round(eps[idx]*100.,3).astype(np.float64);u=np.round(disp if disp is not None else np.zeros(len(pos)),3).astype(np.float64)
        top=float(np.percentile(e,99.9));dfs=getattr(builder,'_defects',[]);dis=bool(show_dislocation and dfs)
        lo,hi=pos.min(0),pos.max(0);L=float(np.max(hi-lo));v=np.ones(3)/np.sqrt(3.)
        dist=np.full(len(pos),np.inf);cut=np.zeros(len(pos));lines=[]
        for k,d in enumerate(dfs):
            ax_=d['xi'] if d['kind']=='line' else d['n'];o=d['o'] if d['kind']=='line' else d['c'];r=pos-o
            if d['kind']=='line':
                dk=np.linalg.norm(np.cross(r,ax_),axis=1)
                t=(np.array([[x,y,z] for x in(lo[0],hi[0]) for y in(lo[1],hi[1]) for z in(lo[2],hi[2])])-o)@ax_
                t0,t1=t.min()-0.15*np.ptp(t),t.max()+0.15*np.ptp(t);lines.append(np.stack([o+t0*ax_,o+t1*ax_]))
            else:
                h=r@ax_;rho=np.linalg.norm(r-np.outer(h,ax_),axis=1);dk=np.sqrt((rho-d['R'])**2+h**2)
                p1=np.cross(ax_,[1.,0,0] if abs(ax_[0])<0.9 else [0,1.,0]);p1/=np.linalg.norm(p1);p2=np.cross(ax_,p1)
                th=np.linspace(0,2*np.pi,97);lines.append(o+d['R']*(np.outer(np.cos(th),p1)+np.outer(np.sin(th),p2)))
            if k==0:
                # section plane through the defect, facing the default camera
                nc=v-(v@ax_)*ax_;nc=nc/np.linalg.norm(nc) if np.linalg.norm(nc)>1e-6 else np.cross(ax_,[0,0,1.])/max(np.linalg.norm(np.cross(ax_,[0,0,1.])),1e-9)
                cut=r@nc
            dist=np.minimum(dist,dk)
        bmag=float(np.linalg.norm(dfs[0]['b'])) if dfs else 0.
        if dis:
            rc=round(max(2.*bmag,1.),1);core=dist<=rc;cs='Turbo';hop=1.;thr=rc
            cmax=round(max(float(np.percentile(e[core],95)) if core.any() else 1.,1e-3),2)
            pal=[CPK.get(x,'#AAA') for x in dict.fromkeys(sp)];ci=np.array([pal.index(CPK.get(x,'#AAA')) for x in sp])
        else:
            thr=0.;cs='Viridis';hop=0.06;cmax=round(max(float(np.percentile(e,99.5)),1e-3),2);core=e>=thr
            pal=[_th.pick('#7d8fa8','#8a8072')];ci=np.zeros(len(pos),int)
        traces.append(go.Scatter3d(x=pos[core,0],y=pos[core,1],z=pos[core,2],mode='markers',name='Dislocation core' if dis else 'Atoms',
            customdata=np.stack([e[core],u[core]],1),
            marker=dict(size=atom_size+(1 if dis else 0),color=e[core],colorscale=cs,cmin=0.,cmax=cmax,opacity=1.,
                showscale=True,colorbar=dict(title=dict(text='strain (%)'),thickness=12,len=0.6,x=0.02),line=dict(width=0)),
            hovertemplate='strain %{customdata[0]:.2f} %<br>|u| %{customdata[1]:.3f} A<extra></extra>'))
        traces.append(go.Scatter3d(x=pos[~core,0],y=pos[~core,1],z=pos[~core,2],mode='markers',name='Crystal' if dis else 'Host lattice',
            marker=dict(size=atom_size if dis else max(1,atom_size-1),color=[pal[i] for i in ci[~core]],opacity=hop,line=dict(width=0)),hoverinfo='skip',visible=hop>0))
        lc=_th.pick('#ff3df2','#c2009f')
        for k,ln in enumerate(lines):
            d=dfs[k];bt=' '.join(f'{x:.2f}' for x in d['b'])
            traces.append(go.Scatter3d(x=ln[:,0],y=ln[:,1],z=ln[:,2],mode='lines',name='Dislocation line' if d['kind']=='line' else 'Dislocation loop',
                line=dict(color=lc,width=9),showlegend=k==0,hovertemplate=f'b = ({bt}) A<extra></extra>'))
        nat=2;fin=np.isfinite(dist)
        dv=dict(x=np.round(pos[:,0],2).tolist(),y=np.round(pos[:,1],2).tolist(),z=np.round(pos[:,2],2).tolist(),e=e.tolist(),u=u.tolist(),
                r=np.round(np.where(fin,dist,1e9),2).tolist(),s=np.round(cut,2).tolist(),pal=pal,ci=ci.tolist(),
                thr=thr,top=round(max(top,thr+0.01),2),rmax=round(max(L/2.,thr+1.),1),cmax=cmax,umax=round(max(float(u.max()),1e-3),3),
                dis=dis,hop=hop,smin=round(float(cut.min())-1.,1),smax=round(float(cut.max())+1.,1),cut=round(float(cut.max())+1.,1),sec=bool(dfs))
    else:
        for s in dict.fromkeys(sp):
            m=sa==s;p_=pos[m]
            traces.append(go.Scatter3d(x=p_[:,0],y=p_[:,1],z=p_[:,2],mode='markers',name=s,marker=dict(size=atom_size,color=CPK.get(s,'#AAA'),opacity=1.,line=_th.pick(dict(width=0),dict(width=1,color='rgba(40,32,24,.45)'))),hovertemplate=f'<b>{s}</b><br>%{{x:.2f}},%{{y:.2f}},%{{z:.2f}}<extra></extra>'));nat+=1
    bond_trace_idx=-1
    if show_bonds:
        cfg=builder.config;M=cfg.lattice_vectors_cartesian;nb=len(cfg.BASIS_COORDS)
        bc=np.array([np.array(f)[0]*M[0]+np.array(f)[1]*M[1]+np.array(f)[2]*M[2] for f in cfg.BASIS_COORDS])
        if nb>1:
            from scipy.spatial.distance import pdist;dists=pdist(bc);cutoff=dists[dists>0.1].min()*1.15 if len(dists[dists>0.1])>0 else cfg.LATTICE_A*0.75
        else: cutoff=cfg.LATTICE_A*0.75
        if len(pos)<80000:
            from scipy.spatial import cKDTree;pairs=cKDTree(pos).query_pairs(cutoff)
            if 0<len(pairs)<500000:
                bx,by,bz=[],[],[]
                for i,j in pairs: bx+=[pos[i,0],pos[j,0],None];by+=[pos[i,1],pos[j,1],None];bz+=[pos[i,2],pos[j,2],None]
                traces.append(go.Scatter3d(x=bx,y=by,z=bz,mode='lines',name='Bonds',line=dict(color=_th.c('rgba(255,255,255,0.25)'),width=1),hoverinfo='skip'));bond_trace_idx=len(traces)-1
    cfg=builder.config;M=cfg.lattice_vectors_cartesian;nx,ny,nz=cfg.SUPERCELL_MULT
    v=np.array([[i,j,k] for i in(0,nx) for j in(0,ny) for k in(0,nz)],float);corners=v@M
    edges=[(0,1),(0,2),(0,4),(1,3),(1,5),(2,3),(2,6),(4,5),(4,6),(3,7),(5,7),(6,7)]
    ex,ey,ez=[],[],[]
    for i,j in edges: ex+=[corners[i,0],corners[j,0],None];ey+=[corners[i,1],corners[j,1],None];ez+=[corners[i,2],corners[j,2],None]
    traces.append(go.Scatter3d(x=ex,y=ey,z=ez,mode='lines',line=dict(color=_th.pick('#FFF','#5c5446'),width=2),opacity=.5,hoverinfo='skip',showlegend=False))
    sz=cfg.particle_size_nm;ax=dict(backgroundcolor=_th.c('#0a0d12'),gridcolor=_th.c('rgba(255,255,255,.08)'),showbackground=True,color=_th.c('#c0c4cc'),zeroline=False)
    dc=cfg.DISLOCATION;dl=cfg.DISLOCATION_LOOP
    ds=""
    if dc: ds=f" | disl:{dc.dtype}@({dc.pos_frac[0]:.2f},{dc.pos_frac[1]:.2f})"
    if dl: ds=f" | loop R={dl.radius_angstrom:.0f}A"
    fig=go.Figure(data=traces)
    # Camera: for hex/layered systems, tilt to show lateral arrangement
    cam=dict(eye=dict(x=1.6,y=0.4,z=0.8)) if cfg.LATTICE_GAMMA==120 else dict(eye=dict(x=1.25,y=1.25,z=1.25))
    fig.update_layout(title=dict(text=f'{cfg.MATERIAL_NAME} {nx}x{ny}x{nz} {sz[0]:.1f}x{sz[1]:.1f}x{sz[2]:.1f}nm {len(pos):,}atoms{ds}',font=dict(size=12,color=_th.c('#c0c4cc')),x=.5,xanchor='center'),scene=dict(xaxis=dict(**ax,title='x(A)'),yaxis=dict(**ax,title='y(A)'),zaxis=dict(**ax,title='z(A)'),aspectmode='data',camera=cam,bgcolor=_th.c('#0a0d12')),paper_bgcolor=_th.c('#0d0e12'),font=dict(family='Consolas,monospace',size=11,color=_th.c('#c0c4cc')),legend=dict(bgcolor=_th.c('rgba(15,15,20,.8)'),bordercolor=_th.c('rgba(255,255,255,.15)'),borderwidth=1,font=dict(size=10)),margin=dict(l=0,r=0,t=40,b=0),template=_th.plotly_template())
    html=fig.to_html(include_plotlyjs=True,full_html=True,config={'displaylogo':False,'toImageButtonOptions':{'filename':'cdi_st_lattice','scale':2}},post_script=_DONE)
    idxs=str(list(range(nat)));bond_js="";bond_js_fn=""
    if bond_trace_idx>=0:
        bond_js=f'<div style="margin-bottom:6px"><label><input type="checkbox" id="bondTgl" checked onchange="tglBond(this.checked)" style="accent-color:#4f98a3"> Show bonds</label></div>'+_sr("Bond width","bw","0.5","5","1","0.5","updBw","")
        bond_js_fn=f'window.tglBond=function(on){{Plotly.restyle(gd,{{visible:on}},[{bond_trace_idx}])}};window.updBw=function(v){{document.getElementById("bwV").innerText=v;Plotly.restyle(gd,{{"line.width":Number(v)}},[{bond_trace_idx}])}};'
    strain_ctrl="";strain_js=""
    if dv is not None:
        import json
        strain_ctrl=((_sr("Core radius","thr","0",str(dv['rmax']),str(dv['thr']),"0.5","updThr","A") if dv['dis'] else
                      _sr("Hide below","thr","0",str(dv['top']),str(dv['thr']),"0.05","updThr","%"))
            +_sr("Crystal" if dv['dis'] else "Host lattice","hop","0","1" if dv['dis'] else "0.6",str(dv['hop']),"0.02","updHop","")
            +(_sr("Section","cut",str(dv['smin']),str(dv['smax']),str(dv['cut']),"0.5","updCut","A") if dv['sec'] else "")
            +_sr("Colour max","cmx","0",str(max(dv['top'],dv['cmax'])),str(dv['cmax']),"0.01","updCmx","")
            +'<div style="margin-bottom:6px"><span style="display:inline-block;width:100px">Colour by</span>'
            '<select id="cby" onchange="setBy(this.value)" style="background:#161b22;color:#c0c4cc;border:1px solid rgba(255,255,255,.15);font:inherit">'
            '<option value="e">local strain (%)</option><option value="u">displacement |u| (A)</option></select></div>')
        strain_js=('var D='+json.dumps(dv,separators=(',',':'))+',S={by:"e"},T=null;'
            'function split(){var cx=[],cy=[],cz=[],cc=[],cd=[],hx=[],hy=[],hz=[],hc=[];'
            'for(var i=0;i<D.x.length;i++){if(D.s[i]>D.cut)continue;'
            'if(D.dis?D.r[i]<=D.thr:D.e[i]>=D.thr){cx.push(D.x[i]);cy.push(D.y[i]);cz.push(D.z[i]);'
            'cc.push(S.by=="e"?D.e[i]:D.u[i]);cd.push([D.e[i],D.u[i]])}else{hx.push(D.x[i]);hy.push(D.y[i]);hz.push(D.z[i]);hc.push(D.pal[D.ci[i]])}}'
            'Plotly.restyle(gd,{x:[cx,hx],y:[cy,hy],z:[cz,hz],"marker.color":[cc,hc]},[0,1]);Plotly.restyle(gd,{customdata:[cd]},[0])}'
            'function later(){clearTimeout(T);T=setTimeout(split,150)}'
            'window.updThr=function(v){document.getElementById("thrV").innerText=v+(D.dis?"A":"%");D.thr=Number(v);later()};'
            'window.updCut=function(v){document.getElementById("cutV").innerText=v+"A";D.cut=Number(v);later()};'
            'window.updHop=function(v){document.getElementById("hopV").innerText=v;Plotly.restyle(gd,{"marker.opacity":Number(v),visible:Number(v)>0},[1])};'
            'window.updCmx=function(v){document.getElementById("cmxV").innerText=v;Plotly.restyle(gd,{"marker.cmax":Number(v)},[0])};'
            'window.setBy=function(b){S.by=b;var m=b=="e"?Math.max(D.top,D.cmax):D.umax,c=b=="e"?D.cmax:D.umax,r=document.getElementById("cmx");'
            'r.max=m;r.step=m/200;r.value=c;document.getElementById("cmxV").innerText=c;'
            'Plotly.restyle(gd,{"marker.cmin":0,"marker.cmax":c,"marker.colorbar.title.text":b=="e"?"strain (%)":"|u| (A)"},[0]);split()};'
            'window.updSz=function(v){document.getElementById("aszV").innerText=v;var n=parseInt(v);'
            'Plotly.restyle(gd,{"marker.size":[n+(D.dis?1:0),D.dis?n:Math.max(1,n-1)]},[0,1])};')
    PANEL=_SL+_hdr('Lattice View')+_sr("Atom size","asz","1","12",str(atom_size),"1","updSz","")+strain_ctrl+bond_js+f'</div></div><script>(function(){{var gd=document.querySelector(".plotly-graph-div");window.updSz=function(v){{document.getElementById("aszV").innerText=v;Plotly.restyle(gd,{{"marker.size":parseInt(v)}},{idxs})}};{bond_js_fn}{strain_js}}})();</script>'
    html=html.replace('<body>','<body>'+_loading_html('Rendering 3D Lattice...'),1)
    return html.replace('</body>',_th.c(PANEL)+'</body>',1)

def bragg_html_with_controls(sim,downsample=None,threshold_frac=1e-4,noise_opts=None,vol=None,frame_label=''):
    import plotly.graph_objects as go
    if sim.diff_volume is None: return None
    if vol is None:
        vol=sim.diff_volume.copy()
        if noise_opts: vol=add_experimental_noise(vol,**noise_opts)
    # the browser builds every isosurface from all grid points: about 86^3 keeps it quick
    if not downsample: downsample=max(2,int(np.ceil(vol.shape[0]/86)))
    d3=vol[::downsample,::downsample,::downsample]
    qx=sim.q_grids['qx'][::downsample];qy=sim.q_grids['qy'][::downsample];qz=sim.q_grids['qz'][::downsample]
    vl=np.log10(d3+1.).astype(np.float32);vm=float(vl.max())
    QX,QY,QZ=np.meshgrid(qx,qy,qz,indexing='ij')
    fig=go.Figure()
    fig.add_trace(go.Volume(x=QX.ravel(),y=QY.ravel(),z=QZ.ravel(),value=vl.ravel(),isomin=vm*.75,isomax=vm,opacity=1,surface_count=21,colorscale=[[0,'#030d1e'],[.12,'#0a2a6e'],[.30,'#1060c8'],[.50,'#30b0e8'],[.65,'#e8d830'],[.80,'#e87010'],[.92,'#d01808'],[1.,'#ffffff']],showscale=True,colorbar=dict(thickness=14,len=.9,title=dict(text='log10(I+1)',side='right'),tickfont=dict(size=10,color=_th.c('#c0c4cc'))),caps=dict(x_show=False,y_show=False,z_show=False)))
    cfg=sim.config;sz=cfg.particle_size_nm;ax=dict(backgroundcolor=_th.c('#080a0e'),gridcolor=_th.c('rgba(255,255,255,.09)'),showbackground=True,color=_th.c('#c0c4cc'),zeroline=False)
    noise_str=""
    if noise_opts:
        parts=[]
        if noise_opts.get('poisson'): parts.append("Poisson")
        if noise_opts.get('readout_noise',0)>0: parts.append("readout")
        if noise_opts.get('air_scatter',0)>0: parts.append("air")
        if noise_opts.get('dead_pixels_frac',0)>0: parts.append("dead")
        if parts: noise_str=" | "+", ".join(parts)
    if frame_label: noise_str+=" | "+frame_label
    fig.update_layout(template=_th.plotly_template(),paper_bgcolor=_th.c('#0d0e12'),scene=dict(xaxis=dict(**ax,title='qx(1/A)'),yaxis=dict(**ax,title='qy(1/A)'),zaxis=dict(**ax,title='qz(1/A)'),camera=dict(eye=dict(x=1.4,y=1.4,z=.7)),aspectmode='data'),font=dict(family='Consolas,monospace',size=11,color=_th.c('#c0c4cc')),title=dict(text=f'{cfg.MATERIAL_NAME} {sim.reflection["hkl_str"]} | {sz[0]:.0f}x{sz[1]:.0f}x{sz[2]:.0f}nm{noise_str}',font=dict(size=12),x=.5,xanchor='center'),margin=dict(l=0,r=0,t=40,b=0))
    # Fringe measurement JS
    measure_js="""<div id="meas" style="position:fixed;top:16px;right:16px;z-index:9999;background:rgba(13,14,18,.93);border:1px solid rgba(255,255,255,.13);border-radius:10px;padding:8px 12px;font-family:Consolas,monospace;font-size:11px;color:#c0c4cc;display:none">
<div style="color:#4f98a3;font-weight:700;margin-bottom:4px">Measure fringes</div>
<div id="mpts">Click 2 points on the 3D plot</div>
<div id="mdist" style="color:#3fb950;font-weight:700;margin-top:4px"></div></div>"""
    html=fig.to_html(include_plotlyjs=True,full_html=True,config={'displaylogo':False,'toImageButtonOptions':{'filename':'cdi_st_bragg_peak','scale':2}},post_script=_DONE)
    html=html.replace('<body>','<body>'+_loading_html('Rendering 3D Bragg Peak...'),1)
    PANEL=_SL+_hdr('Bragg Peak Controls')+_sr("Iso min","imin","0","100","75","1","updImin")+_sr("Iso max","imax","0","100","100","1","updImax")+_sr("Opacity","opac","5","100","100","5","updOp")+_sr("Surfaces","sc","3","50","21","1","updSc","")+f'<div style="margin-top:8px"><label><input type="checkbox" id="measTgl" onchange="tglMeas(this.checked)" style="accent-color:#4f98a3"> Measure distance</label></div></div></div>'
    PANEL+=measure_js
    PANEL+=f"""<script>(function(){{var gd=document.querySelector(".plotly-graph-div"),VM={vm:.6f};
window.updImin=function(p){{document.getElementById("iminV").innerText=p+"%";Plotly.restyle(gd,{{isomin:VM*p/100}},[0])}};
window.updImax=function(p){{document.getElementById("imaxV").innerText=p+"%";Plotly.restyle(gd,{{isomax:VM*p/100}},[0])}};
window.updOp=function(p){{var v=p/100;document.getElementById("opacV").innerText=p+"%";Plotly.restyle(gd,{{opacity:v}},[0])}};
window.updSc=function(v){{document.getElementById("scV").innerText=v;Plotly.restyle(gd,{{"surface_count":Number(v)}},[0])}};
var mp=[],measuring=false;
window.tglMeas=function(on){{measuring=on;mp=[];document.getElementById("meas").style.display=on?"block":"none";document.getElementById("mpts").innerText="Click 2 points";document.getElementById("mdist").innerText=""}};
gd.on("plotly_click",function(d){{if(!measuring||!d.points.length)return;var p=d.points[0];mp.push({{x:p.x,y:p.y,z:p.z}});
if(mp.length==1)document.getElementById("mpts").innerText="Pt1: ("+p.x.toFixed(4)+","+p.y.toFixed(4)+","+p.z.toFixed(4)+") - click 2nd";
if(mp.length>=2){{var dx=mp[1].x-mp[0].x,dy=mp[1].y-mp[0].y,dz=mp[1].z-mp[0].z,dist=Math.sqrt(dx*dx+dy*dy+dz*dz);
var d_ang=2*Math.PI/dist;document.getElementById("mdist").innerText="dq="+dist.toFixed(4)+" 1/A => d="+d_ang.toFixed(2)+" A ("+( d_ang/10).toFixed(3)+" nm)";
document.getElementById("mpts").innerText="Pt1-Pt2: dq="+dist.toFixed(4);mp=[]}}}});
}})();</script>"""
    return html.replace('</body>',_th.c(PANEL)+'</body>',1)
