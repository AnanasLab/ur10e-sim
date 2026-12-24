    def bake_context(self,variant):
        if variant=='live':
            self.splats.SetActive(True)
            return True
        if variant=='baked':
            self.splats.SetActive(False)
            return True
        # Hide only the physical apparatus in the scratch session. The walls, lamps,
        # carpet, ceiling, and residual field produce the same room as the normal RTX camera.
        u=self.stage
        children=list(u.GetPrimAtPath('/World/PhysicalStand').GetChildren())
        for p in children:
            if p.GetName().startswith(('Baked_','Carpet','Ceiling_','env_light','_materials')):continue
            p.SetActive(False)
        for path in ['/World/UR10e','/World/Objects','/World/ZincCaps','/World/Details']:
            if u.GetPrimAtPath(path):u.GetPrimAtPath(path).SetActive(False)
        assert not self.cfg.robot and not self.cfg.chess
        from .surround import detached
        source=np.load(ART/'surround/gaussian.npz')
        sh=np.load(ROOT/'data'/(variant+'_sh.npy'))
        mask=detached(source['xyz'],.082)
        if variant=='raw':assert np.max(abs(sh-source['sh']))<2.e-5
        a=sh[mask].copy()
        a[:,0,:]=.68*a[:,0,:]-.32*.5/.28209479
        a[:,1:]*=.68
        from pxr import Vt
        self.splats.GetAttribute("radiance:sphericalHarmonicsCoefficients").Set(
            Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a.reshape(-1,3),'f')))
        self.warm=False
        return int(mask.sum())

