"""
Builds data/weapons.json for the Splatoon 3 range tool from Leanny's parameter dump.

Model (follows the community "Calculating weapon range" sheet):
  * every projectile flies straight -> brake -> free fall, game defaults for missing params
  * the shooter's muzzle is 1.0 unit above flat ground
  * the target is a standing player: a column TARGET_HEIGHT tall, TARGET_RADIUS wide
  * distances are measured from the shooter to the near edge of the target's hitbox
  * for every distance the best aim angle (most damage, then fastest) is chosen; the
    flat (0 deg) shot is kept too
Damage is in tenths of HP (1000 = splat). Units: game units (1 test-range line = 5 units).
"""
import json, math, sys
import numpy as np

# usage: python scripts/extract.py [path/to/Leanny/splat3/data]   (uses the newest game version)
ROOT = sys.argv[1] if len(sys.argv) > 1 else 'splat3/data'
VER = json.load(open(f'{ROOT}/../versions.json'))[-1]
OUT = 'data/weapons.json'
WDIR = f'{ROOT}/parameter/{VER}/weapon'

DEF = dict(GoStraightToBrakeStateFrame=4, BrakeAirResist=0.36, BrakeGravity=0.07,
           BrakeToFreeStateFrame=4, BrakeToFreeVelocityY=-0.15,
           FreeGravity=0.016, FreeAirResist=0.02)
SHOT_HEIGHT = 1.0
TARGET_RADIUS = 0.5
TARGET_HEIGHT = 1.6
ANGLES = list(range(-10, 61, 1))
STEP = 0.1
GRID = np.round(np.arange(0, 45.0001, STEP), 3)

# hidden-default timings, from Inkipedia frame data
BRELLA_TIMING = {'WeaponShelterNormal': (30, 8), 'WeaponShelterWide': (52, 10),
                 'WeaponShelterCompact': (26, 8), 'WeaponShelterFocus': (35, 8)}
BRUSH_INTERVAL = {'WeaponBrushMini': 6, 'WeaponBrushNormal': 10, 'WeaponBrushHeavy': 15}


def sim(mp, speed, angle=0.0, h=SHOT_HEIGHT, z0=0.0, burst=None, bounce=None, bounces=None,
        vy_add=0.0, maxf=300):
    g = lambda k: mp.get(k, DEF.get(k))
    s = speed
    gsend = mp.get('GoStraightStateEndMaxSpeed', s)
    gsf = g('GoStraightToBrakeStateFrame')
    a = math.radians(angle)
    z, y = z0, h
    vz, vy = s * math.cos(a), s * math.sin(a) + vy_add
    F, Z, Y = [0.0], [z], [y]
    f = 0; state = 'straight'; bi = 0; nb = 0
    lim = burst or maxf
    while f < lim:
        if f >= gsf:
            if state == 'straight':
                sp = math.hypot(vz, vy)
                if sp > gsend: vz *= gsend / sp; vy *= gsend / sp
                state = 'brake'
            if state == 'brake':
                k = 1 - g('BrakeAirResist'); vz *= k; vy = k * vy - g('BrakeGravity'); bi += 1
                if bi >= g('BrakeToFreeStateFrame') or vy < g('BrakeToFreeVelocityY'): state = 'free'
            else:
                k = 1 - g('FreeAirResist'); vz *= k; vy = k * vy - g('FreeGravity')
        z += vz; y += vy; f += 1
        if y < 0:
            if bounce is not None:
                nb += 1
                if bounces and nb >= bounces:
                    F.append(f); Z.append(z); Y.append(0.0); break
                y = -y
                sp = math.hypot(vz, vy); sc = min(1.0, bounce / sp) if sp else 1
                vz *= sc; vy = abs(vy) * sc
            else:
                t = Y[-1] / (Y[-1] - y)
                F.append(F[-1] + t); Z.append(Z[-1] + t * (z - Z[-1])); Y.append(0.0); break
        F.append(f); Z.append(z); Y.append(y)
        if vz < 0.003: break
    return dict(F=np.array(F), Z=np.array(Z), Y=np.array(Y), burst=bool(burst) and f >= lim)


def along(tr, dz):
    """frames & height when the shot reaches horizontal distance dz (arrays); nan if never."""
    Z = tr['Z']
    zmono = np.maximum.accumulate(Z)
    fr = np.interp(dz, zmono, tr['F'], right=np.nan)
    y = np.interp(dz, zmono, tr['Y'], right=np.nan)
    early = dz < Z[0]          # target inside the spawn offset: hit on the first frame
    fr[early] = tr['F'][0]; y[early] = tr['Y'][0]
    return fr, y


def falloff(dp, fr):
    vmax = dp.get('ValueMax', 0); vmin = dp.get('ValueMin', vmax)
    rs = dp.get('ReduceStartFrame', -1); re_ = dp.get('ReduceEndFrame', -1)
    if rs < 0 or re_ <= rs: return np.full_like(fr, vmax, dtype=float)
    t = np.clip((fr - rs) / (re_ - rs), 0, 1)
    return vmax + (vmin - vmax) * t


def curve(pts, d):
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    return np.interp(d, xs, ys)


def col_r(cp, default=0.2):
    if not cp: return default
    return cp.get('EndRadiusForPlayer', cp.get('InitRadiusForPlayer', default))


# ---- a "shot" = list of projectiles fired by one action ----
# projectile dict: tr, r, ha (horizontal deg), dmg(fr, d) -> array, group, delay
def evaluate(shot_fn, angles, cap=None, combine='sum', blast=None):
    """Best damage & frames per GRID distance across aim angles."""
    best_d = np.zeros_like(GRID); best_f = np.full_like(GRID, np.nan); best_a = np.full_like(GRID, np.nan)
    trajs = {}
    for a in angles:
        projs = shot_fn(a)
        trajs[a] = projs[0]['tr']
        tot = np.zeros_like(GRID); fmin = np.full_like(GRID, np.inf); fmax = np.full_like(GRID, -np.inf)
        groups = {}; gfirst = {}
        for p in projs:
            dz = np.maximum(GRID - p['r'], 0)
            fr, y = along(p['tr'], dz)
            ok = ~np.isnan(fr) & (y >= -p['r'] - 1e-9) & (y <= TARGET_HEIGHT + p['r'])
            if p.get('ha') or p.get('hx'):   # sideways angle, and sideways start offset
                ok &= np.abs(p.get('hx', 0) + np.tan(math.radians(p.get('ha', 0))) * dz) <= TARGET_RADIUS + p['r']
            dmg = np.where(ok, p['dmg'](np.nan_to_num(fr), GRID), 0.0)
            if combine == 'groupmax':
                g = p.get('group', 0)
                groups[g] = np.maximum(groups.get(g, 0), dmg)
                gfirst[g] = np.where(ok, np.minimum(gfirst.get(g, np.inf), np.nan_to_num(fr) + p.get('delay', 0)), gfirst.get(g, np.inf))
            else:
                tot += dmg
            arrive = np.nan_to_num(fr) + p.get('delay', 0)
            fmin = np.where(ok, np.minimum(fmin, arrive), fmin)
            fmax = np.where(ok, np.maximum(fmax, arrive), fmax)
        if combine == 'groupmax':
            tot = sum(groups.values()) if groups else tot
            if len(gfirst) > 1:   # e.g. Dread Wringer's two blobs: the summed damage lands with the later group
                fl = np.stack([np.where(np.isfinite(v), v, -np.inf) for v in gfirst.values()])
                fmin = np.where(np.isfinite(fmin), fl.max(axis=0), fmin)
        else:   # summed projectiles (bubbles, pellets, arrows): damage is complete when the last one lands
            fmin = np.where(np.isfinite(fmax), fmax, fmin)
        if blast:   # explosion where the lead projectile ends (blasters, Explosher)
            tr = projs[0]['tr']
            zb, yb, fb = tr['Z'][-1], tr['Y'][-1], tr['F'][-1]
            dh = np.maximum(GRID - zb, 0) if blast.get('front_only') else np.abs(GRID + TARGET_RADIUS - zb) - TARGET_RADIUS
            dh = np.maximum(dh, 0)
            dv = max(0.0, yb - TARGET_HEIGHT)
            dist = np.hypot(dh, dv)
            bd = np.where(dist <= blast['pts'][-1][0], curve(blast['pts'], dist), 0.0)
            if blast.get('mode') == 'either':
                use = bd > tot
                fmin = np.where(use, fb, fmin)
                tot = np.maximum(tot, bd)
            else:
                fmin = np.where((bd > 0) & np.isinf(fmin), fb, fmin)
                tot = tot + bd
        if cap: tot = np.minimum(tot, cap)
        fmin = np.where(np.isinf(fmin), np.nan, fmin)
        better = (tot > best_d + 1e-6) | ((np.abs(tot - best_d) <= 1e-6) & (tot > 0) & (np.nan_to_num(fmin, nan=1e9) < np.nan_to_num(best_f, nan=1e9)))
        best_d = np.where(better, tot, best_d); best_f = np.where(better, fmin, best_f); best_a = np.where(better, a, best_a)
    return best_d, best_f, best_a, trajs


def pack(best_d, best_f, best_a=None):
    idx = np.nonzero(best_d > 0)[0]
    if len(idx) == 0: return [], 0
    last = idx[-1]
    rows = []
    for i in range(last + 1):
        row = [float(GRID[i]), round(float(best_d[i]), 1), None if np.isnan(best_f[i]) else round(float(best_f[i]), 1)]
        if best_a is not None: row.append(None if np.isnan(best_a[i]) else int(best_a[i]))
        rows.append(row)
    return rows, float(GRID[last])


def traj_pts(tr):
    n = len(tr['F']); step = max(1, n // 50)
    ii = list(range(0, n, step))
    if ii[-1] != n - 1: ii.append(n - 1)
    return [[round(float(tr['F'][i]), 1), round(float(tr['Z'][i]), 2), round(float(tr['Y'][i]), 2)] for i in ii]


def make_mode(key, label, shot_fn, first, interval, extra=None, cap=None, combine='sum', blast=None, aim=True):
    bd, bf, ba, trajs = evaluate(shot_fn, ANGLES if aim else [0], cap, combine, blast)
    fd, ff, _, _ = evaluate(shot_fn, [0], cap, combine, blast)
    rows, reach = pack(bd, bf, ba)
    frows, freach = pack(fd, ff)
    best_angle = int(rows[-1][3]) if rows and rows[-1][3] is not None else 0
    flat_tr = trajs.get(0) or shot_fn(0)[0]['tr']
    m = dict(key=key, label=label, reach=round(reach, 2), flatReach=round(freach, 2),
             land=round(float(flat_tr['Z'][-1]), 2),
             dmg=rows, dmgFlat=frows, first=first, interval=interval,
             traj=traj_pts(flat_tr), trajBest=traj_pts(shot_fn(best_angle)[0]['tr']), bestAngle=best_angle)
    if extra: m.update(extra)
    return m


def P(tr, r, dmg, **kw):
    return dict(tr=tr, r=r, dmg=dmg, **kw)


# ---------------- classes ----------------
def shooter_mode(key, label, mp, dp, rb, first, interval, speed=None, extra=None):
    spd = speed if speed is not None else mp.get('SpawnSpeed', 1)
    fn = lambda a: [P(sim(mp, spd, a), rb, lambda fr, d: falloff(dp, fr))]
    return make_mode(key, label, fn, first, interval, extra)


def shooter(name, p):
    w = p.get('WeaponParam', {}); rb = col_r(p.get('CollisionParam'))
    rep = w.get('RepeatFrame', 6); first = w.get('PreDelayFrame_HumanShot', 1)
    if 'VariableMoveParam' in p:   # Squeezer
        vw = p.get('VariableWeaponParam', {})
        return [shooter_mode('tap', 'Tap shot', p['MoveParam'], p['DamageParam'], rb, first, rep),
                shooter_mode('hold', 'Held stream', p['VariableMoveParam'], p['VariableDamageParam'], rb, first,
                             vw.get('RepeatFrame', rep))]
    extra = None
    if 'TripleShotSpanFrame' in w:
        extra = dict(burstCount=3, burstGap=w['TripleShotSpanFrame'])
    return [shooter_mode('std', 'Standard', p['MoveParam'], p['DamageParam'], rb, first, rep, extra=extra)]


def dualies(name, p):
    w = p.get('WeaponParam', {}); rb = col_r(p.get('CollisionParam'), 0.25)
    rep = w.get('RepeatFrame', 6)
    modes = [shooter_mode('std', 'Standard', p['MoveParam'], p['DamageParam'], rb, 1, rep)]
    # after a dodge roll: Glooga/Douser change their shot (MoveLapOverParam); the others fire faster
    # (LapOver_RepeatFrame) and/or get a bigger hitbox (CollisionLapOverParam)
    lrep = w.get('LapOver_RepeatFrame', rep)
    lrb = col_r(p.get('CollisionLapOverParam') or None, rb)
    if 'MoveLapOverParam' in p or lrep < rep or lrb != rb:
        modes.append(shooter_mode('turret', 'After dodge roll (turret)', {**p['MoveParam'], **p.get('MoveLapOverParam', {})},
                                  p.get('DamageLapOverParam', p['DamageParam']), lrb, 1, lrep))
    return modes


BALLPOINT_SHORT_BULLETS = 10   # Inkipedia: after firing 10 bullets the Ballpoint switches to long range


def splatling(name, p):
    w = p['WeaponParam']; mp = p['MoveParam']; dp = dict(p['DamageParam'])
    rb = col_r(p.get('CollisionParam'))
    rep = w.get('RepeatFrame', 4)
    dpf = dict(dp)
    if dp.get('ValueFullChargeMax'): dpf['ValueMax'] = dp['ValueFullChargeMax']
    f1 = w.get('ChargeFrame_First', 1); f2 = w.get('ChargeFrame_Second', f1)   # full charge = end of the second ring
    d1 = w.get('MaxShootingFrame_First', 40); d2 = w.get('MaxShootingFrame_Second', d1)
    ss = mp.get('SpawnSpeed', 1); fls = mp.get('SpawnSpeedFirstLastAndSecond', ss)
    # firing time grows to MaxShootingFrame_First at the first ring and MaxShootingFrame_Second at full charge
    dur = lambda c: d1 * c / f1 if c <= f1 else d1 + (d2 - d1) * (c - f1) / max(1, f2 - f1)
    if 'VariableMoveParam' in p:   # Ballpoint: 10 short-range bullets, a switch, then long range until the charge runs out
        vmp = p['VariableMoveParam']; vdp = p.get('VariableDamageParam', dp); vsp = p.get('VariableShotParam', {})
        vrep = vsp.get('RepeatFrame', rep); switch = vsp.get('VariableInterpolatedFrame', 10)
        nshort = BALLPOINT_SHORT_BULLETS
        lr_off = nshort * rep + switch            # first long-range bullet leaves this long after firing starts
        sspd = mp.get('SpawnSpeedFirstLastAndSecond', ss); lspd = vmp.get('SpawnSpeedFirstLastAndSecond', vmp.get('SpawnSpeed'))
        lshape = shooter_mode('long', 'Long range (keep firing)', vmp, vdp, rb, lr_off, vrep, speed=lspd)
        sshape = shooter_mode('short', 'Short range (opening shots)', mp, dp, rb, 1, rep, speed=sspd)
        long_ = charge_mode(lshape, mp=vmp, dp=vdp, dpf=vdp, rb=rb, rep=vrep, f2=f2, speed=lambda c: lspd,
                            loaded=lambda c: int(max(0, math.floor((dur(c) - lr_off) / vrep) + 1)) if dur(c) > lr_off else 0,
                            offset=lr_off, refire=True)
        short = charge_mode(sshape, mp=mp, dp=dp, dpf=dp, rb=rb, rep=rep, f2=f2, speed=lambda c: sspd,
                            loaded=lambda c: min(nshort, max(1, round(dur(c) / rep))),
                            offset=0, refire=False)
        return [long_, short]
    full = shooter_mode('charged', 'Charged', mp, dpf, rb, f2, rep, speed=fls)
    # shot speed (so range) grows from SpawnSpeed to SpawnSpeedFirstLastAndSecond over the first ring
    # (Inkipedia: Hydra 1.05 -> 2.4); only a full charge gets ValueFullChargeMax
    return [charge_mode(full, mp=mp, dp=dp, dpf=dpf, rb=rb, rep=rep, f2=f2, speed=lambda c: ss + (fls - ss) * min(c / f1, 1.0),
                        loaded=lambda c: max(1, round(dur(c) / rep)), offset=0, refire=True)]


def charge_mode(shape, mp, dp, dpf, rb, rep, f2, speed, loaded, offset, refire):
    """A splatling starts uncharged and can be let go at any point of its charge; the player lets go as soon as
    enough bullets are loaded to splat at that distance. Perfect play, as for every weapon: every bullet hits, with
    no spread. For every distance this picks the charge and aim that splat soonest.
    offset: frames from the start of firing to this mode's first bullet. refire: a full charge may take more than
    one burst. Rows: [distance, damage per hit, frames, angle, wind-up (charge + offset), bullets loaded,
    bullets fired to splat]."""
    dz = np.maximum(GRID - rb, 0)
    curves = {}
    def curve_for(c, a):
        key = (round(speed(c), 2), c == f2, a)
        if key not in curves:
            fr, y = along(sim(mp, round(speed(c), 2), a), dz)
            ok = ~np.isnan(fr) & (y >= -rb - 1e-9) & (y <= TARGET_HEIGHT + rb)
            fr = np.where(ok, fr, np.nan)
            dmg = np.where(ok, falloff(dpf if c == f2 else dp, np.nan_to_num(fr)), 0.0)
            curves[key] = (dmg, fr)
        return curves[key]
    out = {}
    for aimed in (True, False):
        bt = np.full_like(GRID, np.inf); bc = np.zeros_like(GRID); bv = np.zeros_like(GRID)
        bfr = np.zeros_like(GRID); ba = np.zeros_like(GRID); bk = np.zeros_like(GRID)
        for c in range(1, f2 + 1):
            nl = loaded(c)
            if nl <= 0: continue
            for a in (ANGLES if aimed else [0]):
                dmg, fr = curve_for(c, a)
                v = np.round(dmg, 1)
                live = v > 0
                k = np.where(v >= 1000, 1, np.ceil(1000 / np.where(live, v, 1) - 1e-9))
                live &= (k <= nl) | (refire and c == f2)   # not enough loaded yet; a full charge refires if it must
                t = np.where(live, c + offset + (k - 1) * rep + np.nan_to_num(fr), np.inf)
                better = t < bt - 1e-9
                bt = np.where(better, t, bt); bc = np.where(better, c, bc); bv = np.where(better, v, bv)
                bfr = np.where(better, fr, bfr); ba = np.where(better, a, ba); bk = np.where(better, k, bk)
        rows = []
        for i, g in enumerate(GRID):
            if not np.isfinite(bt[i]): break
            c = int(bc[i])
            rows.append([float(g), float(bv[i]), round(float(bfr[i]), 1), int(ba[i]) if aimed else None, c + offset, loaded(c), int(bk[i])])
        out[aimed] = rows
    m = dict(shape, dmg=out[True], dmgFlat=out[False],
             reach=out[True][-1][0] if out[True] else 0, flatReach=out[False][-1][0] if out[False] else 0)
    ws = [r[4] for r in out[True]]
    m.update(windup=f2 + offset, magazine=loaded(f2))
    if ws: m['windupRange'] = [min(ws), max(ws)]
    return m


def blaster(name, p):
    w = p['WeaponParam']; rb = col_r(p.get('CollisionParam'), 0.285)
    first = w.get('PreDelayFrame_HumanShot', 1); rep = w.get('RepeatFrame', 50)
    direct = p['DamageParam']['ValueMax']
    modes = []
    for key, label, mpk, bpk, blk in [('ground', 'Grounded shot', 'MoveParam', 'BlasterBurstParam', 'BlastParam'),
                                      ('jump', 'Jumping shot', 'MoveJumpParam', 'BlasterBurstJumpParam', 'BlastJumpParam')]:
        if mpk not in p: continue
        mp = {**p['MoveParam'], **p[mpk]}
        bf = p.get(bpk, {}).get('BurstFrame', mp.get('GoStraightToBrakeStateFrame', 4) + 4)
        pts = [(x['Distance'], x['Damage']) for x in p.get(blk, p['BlastParam'])['DistanceDamage']]
        fn = lambda a, mp=mp, bf=bf: [P(sim(mp, mp['SpawnSpeed'], a, burst=bf), rb, lambda fr, d: np.full_like(d, direct, dtype=float))]
        tr0 = fn(0)[0]['tr']
        modes.append(make_mode(key, label, fn, first, rep,
                               dict(kind='blaster', direct=direct, blast=pts, burstDist=round(float(tr0['Z'][-1]), 2),
                                    blastRadius=pts[-1][0]),
                               blast=dict(pts=pts, mode='either')))
    return modes


def charger(name, p):
    w = p.get('WeaponParam', {}); mv = p['MoveParam']; dp = p['DamageParam']
    full = w.get('ChargeFrameFullCharge', 60); mn = w.get('ChargeFrameMinCharge', 8)
    post = w.get('PostDelayFrame', 15)
    muzzle = p.get('WeaponKeepChargeParam', {}).get('MuzzleLocalPos', {}).get('Z', 2.0)
    rb = col_r(p.get('CollisionParam'), 0.125)
    pencil = name == 'WeaponChargerPencil'
    levels = [('full', 'Full charge', mv['DistanceFullCharge'], dp['ValueFullCharge'], mv.get('SpawnSpeedFullCharge', 4.8), full)]
    modes = []
    for key, label, dist, dmg, spd, ch in levels:
        reach = dist + muzzle + rb
        n = int(math.floor(reach / STEP + 1e-9))
        rows = [[round(i * STEP, 2), dmg, round(max(0, i * STEP - muzzle) / spd, 1)] for i in range(n + 1)]
        tr = [[0, 0, SHOT_HEIGHT], [round(dist / spd, 1), round(dist + muzzle, 2), SHOT_HEIGHT]]
        m = dict(key=key, label=label, reach=round(reach, 2), flatReach=round(reach, 2), land=round(dist + muzzle, 2),
                 dmg=rows, dmgFlat=rows, first=ch, interval=(post if pencil and key == 'full' else ch + post),
                 traj=tr, trajBest=tr, bestAngle=0, kind='charger', windup=ch, hitscan=True)
        if key == 'full' and dp.get('ValueMaxCharge') and dp['ValueMaxCharge'] != dp['ValueFullCharge'] and not pencil:
            m['partial'] = dict(dmgMin=dp['ValueMinCharge'], dmgMax=dp['ValueMaxCharge'])
        if pencil and key == 'full':
            m['magazine'] = 5
            m['note'] = 'Fires up to 5 shots per charge.'
        modes.append(m)
    if dp.get('ValueMaxCharge', 0) >= 1000 and not pencil:
        modes.insert(1, charger_partial(w, mv, dp, mn, full, post, muzzle, rb))
    modes.append(charger_charge(mv, dp, mn, full, post, muzzle, rb))
    return modes


def charger_charge(mv, dp, mn, full, post, muzzle, rb):
    """The Charge mode: at every distance, the least charge whose shot reaches it. Damage, range and shot speed rise
    linearly from the tap shot (ChargeFrameMinCharge) to just before full charge (Max values); past that range only a
    full charge reaches. Follow-up shots repeat the same charge plus recovery. Rows: [distance, damage, frames, angle, charge]."""
    lerp = lambda lo, hi, c: lo + (hi - lo) * (c - mn) / max(1, full - 1 - mn)
    levels = [(c, lerp(mv['DistanceMinCharge'], mv['DistanceMaxCharge'], c), lerp(dp['ValueMinCharge'], dp['ValueMaxCharge'], c),
               lerp(mv.get('SpawnSpeedMinCharge', 2.4), mv.get('SpawnSpeedMaxCharge', 4.8), c)) for c in range(mn, full)]
    levels.append((full, mv['DistanceFullCharge'], dp['ValueFullCharge'], mv.get('SpawnSpeedFullCharge', 4.8)))
    rows = []
    for i in range(len(GRID)):
        g = round(i * STEP, 2)
        hit = next((lv for lv in levels if lv[1] + muzzle + rb >= g - 1e-9), None)
        if hit is None: break
        c, _, v, spd = hit
        rows.append([g, round(v, 1), round(max(0, g - muzzle) / spd, 1), 0, c])
    dist = mv['DistanceFullCharge']; spd = mv.get('SpawnSpeedFullCharge', 4.8)
    tr = [[0, 0, SHOT_HEIGHT], [round(dist / spd, 1), round(dist + muzzle, 2), SHOT_HEIGHT]]
    reach = rows[-1][0] if rows else 0
    ws = [r[4] for r in rows]
    return dict(key='charge', label='Charge', reach=reach, flatReach=reach, land=round(dist + muzzle, 2),
                dmg=rows, dmgFlat=rows, first=min(ws), interval=min(ws) + post, post=post, windup=min(ws),
                windupRange=[min(ws), max(ws)], traj=tr, trajBest=tr, bestAngle=0, kind='charger', hitscan=True)


def charger_partial(w, mv, dp, mn, full, post, muzzle, rb):
    """Only a charger whose partial charge can splat in one shot (the Goo Tuber) gets this mode. Damage, range and
    shot speed rise linearly from the tap shot (ChargeFrameMinCharge) to just before full charge (Max values). For
    every distance this picks the charge that splats soonest, counting a fresh charge plus recovery per extra shot.
    Rows: [distance, damage, frames, angle, charge]."""
    lerp = lambda lo, hi, c: lo + (hi - lo) * (c - mn) / max(1, full - 1 - mn)
    rows = []
    for i in range(len(GRID)):
        g = round(i * STEP, 2); best = None
        for c in range(mn, full):
            if lerp(mv['DistanceMinCharge'], mv['DistanceMaxCharge'], c) + muzzle + rb < g - 1e-9: continue
            v = round(lerp(dp['ValueMinCharge'], dp['ValueMaxCharge'], c), 1)
            fr = round(max(0, g - muzzle) / lerp(mv.get('SpawnSpeedMinCharge', 2.4), mv.get('SpawnSpeedMaxCharge', 4.8), c), 1)
            n = 1 if v >= 1000 else math.ceil(1000 / v - 1e-9)
            t = c + (n - 1) * (c + post) + fr
            if best is None or t < best[0] - 1e-9: best = (t, [g, v, fr, 0, c])
        if best is None: break
        rows.append(best[1])
    dist = mv['DistanceMaxCharge']; spd = mv.get('SpawnSpeedMaxCharge', 4.8)
    tr = [[0, 0, SHOT_HEIGHT], [round(dist / spd, 1), round(dist + muzzle, 2), SHOT_HEIGHT]]
    reach = rows[-1][0] if rows else 0
    ws = [r[4] for r in rows]
    return dict(key='partial', label='Partial charge', reach=reach, flatReach=reach, land=round(dist + muzzle, 2),
                dmg=rows, dmgFlat=rows, first=min(ws), interval=min(ws) + post, post=post, windup=full - 1,
                windupRange=[min(ws), max(ws)], traj=tr, trajBest=tr, bestAngle=0, kind='charger', hitscan=True)


def dist_curve(inside):
    pts = [(inside['DamageMaxDistance'], inside['DamageMaxValue']),
           (inside.get('DamageHighDistance', inside['DamageMaxDistance']), inside.get('DamageHighValue', inside['DamageMaxValue'])),
           (inside.get('DamageLowDistance', inside['DamageMinDistance']), inside.get('DamageLowValue', inside['DamageMinValue'])),
           (inside['DamageMinDistance'], inside['DamageMinValue'])]
    out = []
    for q in pts:
        if not out or q[0] > out[-1][0] or q != out[-1]:
            if out and q[0] == out[-1][0]: continue
            out.append(q)
    return out


def swing_mode(key, label, g, first, interval, extra=None):
    """Rollers & brushes: one hit per swing, damage set by distance to the swinger
    (head-on, 'Inside' values), reduced for globs hanging in the air too long."""
    cpts = dist_curve(g['DamageParam']['Inside'])
    dr = g['DamageParam']
    rs, re_, rr = dr.get('DamageRejectStartFrame'), dr.get('DamageRejectEndFrame'), dr.get('DamageRejectRate', 1)
    units = g['Unit']

    def dmg(fr, d):
        v = curve(cpts, d)
        if rs is not None and re_:
            t = np.clip((fr - rs) / (re_ - rs), 0, 1)
            v = v * (1 - (1 - rr) * t)
        return v

    def fn(a):
        out = []
        for u in units:
            up = u.get('UnitParam', {}); mp = up.get('MoveParam', {})
            spd = u.get('SpawnSpeedBase') or mp.get('SpawnSpeed') or 1
            ang = u.get('SpawnRotateXDegreeBase', 0) + a
            out.append(P(sim(mp, spd, ang), col_r(up.get('CollisionParam'), 0.5), dmg, group=0))
        out.sort(key=lambda p: -p['tr']['Z'][-1])
        return out
    return make_mode(key, label, fn, first, interval, dict(kind='swing', **(extra or {})), combine='groupmax')


def roller(name, p):
    vf = p.get('WeaponVerticalSwingParam', {}).get('SwingFrame', 26)
    hf = p.get('WeaponWideSwingParam', {}).get('SwingFrame', 21)
    modes = []
    if 'VerticalSwingUnitGroupParam' in p:
        modes.append(swing_mode('vertical', 'Vertical flick (jumping)', p['VerticalSwingUnitGroupParam'], vf, vf + 12))
    if 'WideSwingUnitGroupParam' in p:
        modes.append(swing_mode('horizontal', 'Horizontal flick', p['WideSwingUnitGroupParam'], hf, hf + 12))
    return modes


def brush(name, p):
    sf = p.get('WeaponSwingParam', {}).get('SwingFrame', 1)
    return [swing_mode('flick', 'Flick', p['SwingUnitGroupParam'], sf, BRUSH_INTERVAL.get(name, 10))]


def slosher(name, p):
    w = p['WeaponParam']; units = p['UnitGroupParam']['Unit']
    lift = w.get('SwingLiftFrame', 12); rep = w.get('RepeatFrame', 30)
    blob = name == 'WeaponSlosherBathtub'
    bb = p.get('BounceGroupParam', {}).get('BounceParam', [])
    blast = None
    bp = p.get('BlastParam')
    if bp and 'DistanceDamage' in bp.get('BlastParam', {}):
        blast = dict(pts=[(x['Distance'], x['Damage']) for x in bp['BlastParam']['DistanceDamage']], mode='add')

    def fn(a):
        out = []
        for i, u in enumerate(units):
            mp = u.get('MoveParam', {})
            spd = u.get('SpawnSpeedGround', mp.get('SpawnSpeed', 1))
            vy_add = u.get('AddSpawnSpeedYRateByXZ', 0) * spd
            dmgv = u['DamageParam'].get('ValueMax', 0)
            r = col_r(u.get('CollisionParam'), 0.5)
            if blob:
                # bubbles leave in a stream: each extra bubble in a unit is released
                # AfterOffsetDelayFrame later and AfterOffsetSpawnSpeed slower
                bmax = next((b.get('BounceAfterMaxSpeed', 0.4) for b in bb if b.get('UnitOrderNum', 0) == i), 0.4)
                for k in range(max(1, u.get('BulletNum', 1))):
                    sk = spd + k * u.get('AfterOffsetSpawnSpeed', 0)
                    tr = sim(mp, sk, a, bounce=bmax, bounces=3, vy_add=u.get('AddSpawnSpeedYRateByXZ', 0) * sk)
                    out.append(P(tr, r, (lambda v: lambda fr, d: np.full_like(d, v, dtype=float))(dmgv),
                                 delay=u.get('UnitDelayFrame', 0) + k * u.get('AfterOffsetDelayFrame', 0)))
            else:
                tr = sim(mp, spd, a, vy_add=vy_add)
                out.append(P(tr, r, (lambda v: lambda fr, d: np.full_like(d, v, dtype=float))(dmgv),
                             group=u['DamageParam'].get('GroupNum', 0), delay=u.get('UnitDelayFrame', 0)))
        out.sort(key=lambda p: -p['tr']['Z'][-1])
        return out
    extra = dict(kind='slosher')
    if blob:
        extra['note'] = 'Bubbles leave in a stream (one big, then three smaller ones 5 frames apart), bounce along the ground and shrink. Damage assumes all 4 reach a target head-on; time to splat waits for the last bubble.'
    if blast:
        extra['blast'] = blast['pts']; extra['blastRadius'] = blast['pts'][-1][0]
    return [make_mode('std', 'Slosh', fn, lift, rep, extra, combine='sum' if blob else 'groupmax', blast=blast)]


def brella(name, p):
    sp = p['spl__BulletShelterShotgunParam']
    cap = sp.get('DamageEffectiveTotalMax')
    interval, first = BRELLA_TIMING.get(name, (30, 8))
    groups = sp['GroupParams']
    count = sum(g.get('TotalNum', 1) for g in groups)

    def fn(a):
        out = []
        for gi, g in enumerate(groups):
            mp = g.get('MoveParam', {}); spd = mp.get('SpawnSpeed', 2.4)
            dp = {'ReduceStartFrame': 8, 'ReduceEndFrame': 24, **g.get('DamageParam', {})}
            r = col_r(g.get('CollisionParam'), 0.2)
            n = g.get('TotalNum', 1); h, v = g.get('HorizontalDegree', 0), g.get('VerticalDegree', 0)
            rnd = g.get('InitVelRandom', 0.0 if gi == 0 else 0.4)
            # each pellet's speed is randomised by +-InitVelRandom: average over 5 evenly spread
            # speeds so the curve shows the *expected* damage, not a best case
            variants = [spd + rnd * t for t in (-1, -0.5, 0, 0.5, 1)] if rnd else [spd]
            wgt = 1 / len(variants)
            for k in range(n):
                th = 2 * math.pi * k / n + (math.pi / n if gi % 2 == 0 and gi else 0)
                for vs in variants:
                    out.append(P(sim(mp, vs, a + v * math.sin(th)), r,
                                 (lambda dp, wgt: lambda fr, d: falloff(dp, fr) * wgt)(dp, wgt),
                                 ha=h * math.cos(th)))
        return out
    return [make_mode('std', 'Shotgun blast', fn, first, interval,
                      dict(kind='brella', pellets=count, cap=cap,
                           note=f'{count} pellets. Damage is the expected total from pellets whose spread still overlaps a {TARGET_RADIUS*2:g}-unit-wide target, averaging over each pellet\'s random speed; capped at {cap/10:g} per shot.'),
                      cap=cap)]


def stringer(name, p):
    bp = p['spl__BulletStringerParam']; wp = p['spl__WeaponStringerParam']
    mp = bp['MoveParam']; dp = bp['DamageParam']; cp = wp['ChargeParam']; sh = wp.get('ShotParam', {})
    rb = col_r(bp.get('CollisionParam'), 0.2)
    n = sh.get('ArrowNum', 3); margin = sh.get('ArrowMargin', 0.2)
    post = cp.get('PostDelayFrame', 10)
    mn = cp.get('ChargeFrameMinCharge', 8); md = cp.get('ChargeFrameMidCharge', 30); fc = cp.get('ChargeFrameFullCharge', 60)
    # Damage, speed and spread all change gradually while charging: from the tap shot (ChargeFrameMinCharge) to the
    # first ring (ChargeFrameMidCharge), then on to full charge. Damage and speed go Min -> Mid -> Max; the arrow
    # angle goes the other way, Max -> Mid -> Min (a missing ArrowAngleMin is 0). Arrows leave ArrowMargin apart,
    # and a negative angle aims them inward, so they cross (Wellstring) before spreading again.
    def at(c, lo, mid, hi):
        if c <= mn: return lo
        if c <= md: return lo + (mid - lo) * (c - mn) / max(1, md - mn)
        return mid + (hi - mid) * (min(c, fc) - md) / max(1, fc - md)
    dmg_at = lambda c: at(c, dp.get('DirectHitDamageMin', 0), dp.get('DirectHitDamageMid', dp.get('DirectHitDamageMin', 0)), dp.get('DirectHitDamageMax', 0))
    spd_at = lambda c: at(c, mp.get('SpawnSpeedMin', mp['SpawnSpeedMax']), mp.get('SpawnSpeedMid', mp['SpawnSpeedMax']), mp['SpawnSpeedMax'])
    ang_at = lambda c: at(c, sh.get('ArrowAngleMax', 8), sh.get('ArrowAngleMid', sh.get('ArrowAngleMax', 8)), sh.get('ArrowAngleMin', 0))
    ks = sorted((i - (n - 1) / 2 for i in range(n)), key=abs)   # arrow slots, centre first

    def shot(c):
        spd, dmg, ang = spd_at(c), dmg_at(c), ang_at(c)
        # (start offset, angle): the outer arrows tilt by the full angle, so the fan spans twice it. This wider
        # reading matches play (Wellstring: arrows start far apart, meet at the first ring, far apart again at full charge).
        arrows = [(k * margin, ang * k / ((n - 1) / 2) if n > 1 else 0) for k in ks]
        v = lambda fr, d: np.full_like(d, dmg, dtype=float)
        # Every stringer fans its arrows sideways on the ground; only a jump shot tilts the bow to fan them vertically.
        def fn(a):
            return [P(sim(mp, spd, a), rb, v, ha=o, hx=x) for x, o in arrows]
        return fn
    note = f'{n} arrows fan out horizontally; damage counts arrows still overlapping the target. Delayed arrow explosions are not counted.'
    full = make_mode('full', 'Full charge', shot(fc), fc, fc + post, dict(kind='stringer', arrows=n, note=note))
    part = make_mode('partial', 'Partial charge', shot(md), md, md + post, dict(kind='stringer', arrows=n, note=note))
    # The partial mode is the best charge short of full at each distance: the one that splats soonest, counting
    # follow-up shots (each a fresh charge plus PostDelayFrame) when one shot is not enough.
    stk = lambda v: 1 if v >= 1000 else math.ceil(1000 / v - 1e-9)
    curves = {c: (evaluate(shot(c), ANGLES)[:3], evaluate(shot(c), [0])[:3]) for c in range(mn, fc + 1)}
    out = {}
    for aimed in (True, False):
        rows = []
        for i, g in enumerate(GRID):
            best = None
            for c, cv in curves.items():
                if c >= fc: continue
                bd, bf, ba = cv[0 if aimed else 1]
                v = round(float(bd[i]), 1)
                if v <= 0: continue
                t = c + (stk(v) - 1) * (c + post) + float(bf[i])
                if best is None or t < best[0] - 1e-9: best = (t, c, v, float(bf[i]), ba[i])
            if best is None: break
            t, c, v, fr, a = best
            rows.append([float(g), v, round(fr, 1), (None if np.isnan(a) else int(a)) if aimed else None, c])
        out[aimed] = rows
    part.update(dmg=out[True], dmgFlat=out[False], reach=out[True][-1][0] if out[True] else 0,
                flatReach=out[False][-1][0] if out[False] else 0, post=post)
    ws = [r[4] for r in out[True]]
    if ws: part['windupRange'] = [min(ws), max(ws)]
    # The Charge mode: at every distance, the least charge whose arrows reach it (any arrow landing counts), with
    # follow-up shots at that same charge.
    crow = {}
    for aimed in (True, False):
        rows = []
        for i, g in enumerate(GRID):
            hit = None
            for c, cv in curves.items():
                bd, bf, ba = cv[0 if aimed else 1]
                if bd[i] > 0: hit = (c, round(float(bd[i]), 1), float(bf[i]), ba[i]); break
            if hit is None: break
            c, v, fr, a = hit
            rows.append([float(g), v, round(fr, 1), (None if np.isnan(a) else int(a)) if aimed else None, c])
        crow[aimed] = rows
    charge = make_mode('charge', 'Charge', shot(fc), mn, mn + post, dict(kind='stringer', arrows=n, note=note))
    charge.update(dmg=crow[True], dmgFlat=crow[False], reach=crow[True][-1][0] if crow[True] else 0,
                  flatReach=crow[False][-1][0] if crow[False] else 0, post=post)
    ws = [r[4] for r in crow[True]]
    if ws: charge['windupRange'] = [min(ws), max(ws)]
    # Like the Goo Tuber among chargers, only a stringer that can splat with a partial charge gets this mode: its
    # arrows converge at the first ring (ArrowAngleMid < 0) and together deal 100 there (the Wellstring). The
    # Tri-Stringer and REEF-LUX only splat in one shot at full charge.
    if sh.get('ArrowAngleMid', sh.get('ArrowAngleMax', 8)) < 0 and n * dp.get('DirectHitDamageMid', 0) >= 1000:
        return [full, part, charge]
    return [full, charge]


def splatana(name, p):
    sp = p['spl__WeaponSaberParam']; sw = sp['SwingParam']; ch = sp.get('ChargeParam', {})
    full = ch.get('ChargeFrameFullCharge', 20)
    modes = []
    for key, label, bkey, skey, off, fb, interval in [
        ('charged', 'Charged slash (vertical)', 'BulletSaberVerticalParam', 'BulletSaberSlashVerticalParam',
         sw.get('ShotBulletOffset_Vertical', {}), full + sw.get('ChargeSwingShotBulletFrame', 6),
         full + sw.get('ChargeSwingFrame', 22) + sw.get('ChargeSwingPostDelayFrame', 14)),
        ('tap', 'Tap slash (horizontal)', 'BulletSaberHorizontalParam', 'BulletSaberSlashHorizontalParam',
         sw.get('ShotBulletOffset_R', {}), sw.get('WeakSwingShotBulletFrame', 9), sw.get('WeakSwingFrame', 26))]:
        bp = p[bkey]; slp = p.get(skey, {})
        mp = {**bp['MoveParam']}; mp.setdefault('GoStraightStateEndMaxSpeed', 10)
        bf = bp.get('BurstParam', {}).get('BurstFrame')
        cps = bp.get('CollisionParam', {}).get('ParamArray', [])
        rb = max([c.get('EndRadiusForPlayer', 0.3) for c in cps] or [0.3])
        bullet = bp['DamageParam'].get('HitDamage', 0)
        slash = slp.get('DamageParam', {}).get('DamageValue', 0)
        box = slp.get('ShapeParam', {})
        reach_slash = box.get('BoxCenter', {}).get('Z', 0.5) + box.get('BoxHalfExtents', {}).get('Z', 1.0) + off.get('Z', 0) * 0 + 0.3
        z0 = off.get('Z', 1.4)
        tall = key == 'charged'

        def fn(a, mp=mp, bf=bf, rb=rb, bullet=bullet, z0=z0, tall=tall):
            tr = sim(mp, mp['SpawnSpeed'], a, z0=z0, burst=bf)
            return [P(tr, rb + (1.6 if tall else 0), lambda fr, d: np.full_like(d, bullet, dtype=float)),
                    P(dict(F=np.array([0.0, 1.0]), Z=np.array([0.0, reach_slash]), Y=np.array([SHOT_HEIGHT, SHOT_HEIGHT])), 0.0,
                      (lambda v: lambda fr, d: np.full_like(d, v, dtype=float))(slash))]
        modes.append(make_mode(key, label, fn, fb, interval,
                               dict(kind='splatana', slash=slash, bullet=bullet, slashReach=round(reach_slash, 2),
                                    windup=full if key == 'charged' else 0), aim=False))
    return modes


CLASSES = [('WeaponShooter', 'Shooters', shooter), ('WeaponBlaster', 'Blasters', blaster), ('WeaponRoller', 'Rollers', roller),
           ('WeaponBrush', 'Brushes', brush), ('WeaponCharger', 'Chargers', charger), ('WeaponSlosher', 'Sloshers', slosher),
           ('WeaponSpinner', 'Splatlings', splatling), ('WeaponManeuver', 'Dualies', dualies), ('WeaponShelter', 'Brellas', brella),
           ('WeaponStringer', 'Stringers', stringer), ('WeaponSaber', 'Splatanas', splatana)]


def main():
    info = json.load(open(f'{ROOT}/mush/{VER}/WeaponInfoMain.json'))
    lang = json.load(open(f'{ROOT}/language/USen.json'))
    names = lang['CommonMsg/Weapon/WeaponName_Main']
    subn, spn = lang['CommonMsg/Weapon/WeaponName_Sub'], lang['CommonMsg/Weapon/WeaponName_Special']
    spec_of = lambda w: w['SpecActor'].split('/')[-1].split('.')[0].split('_Cstm')[0]
    vs = [w for w in info if w['Type'] == 'Versus']
    bases = {}
    for w in vs:
        s = spec_of(w)
        if s.endswith('_O'): s = s[:-2]
        bases.setdefault(s, []).append(w)
    out, problems = [], []
    for spec, ws in bases.items():
        hit = next(((c, f) for pre, c, f in CLASSES if spec.startswith(pre)), None)
        if not hit:
            problems.append(f'{spec}: weapon class not modelled (add it to CLASSES)'); continue
        cls, fn = hit
        base = next((w for w in ws if w['__RowId'].endswith('_00')), ws[0])
        p = json.load(open(f'{WDIR}/{spec}.game__GameParameterTable.json'))['GameParameters']
        st = p.get('MainWeaponSetting', {}).get('WeaponSpeedType', 'Mid')
        if cls == 'Brellas' and spec not in BRELLA_TIMING or cls == 'Brushes' and spec not in BRUSH_INTERVAL:
            problems.append(f'{spec}: no Inkipedia timing (add it to BRELLA_TIMING / BRUSH_INTERVAL)')
        modes = fn(spec, p)
        gy = lambda path: path.split('/')[-1].split('.')[0]
        kits = [dict(name=names.get(w['__RowId'], w['__RowId']), row=w['__RowId'],
                     sub=gy(w['SubWeapon']), sp=gy(w['SpecialWeapon']),
                     subName=subn.get(gy(w['SubWeapon']), gy(w['SubWeapon'])),
                     spName=spn.get(gy(w['SpecialWeapon']), gy(w['SpecialWeapon'])))
                for w in sorted(ws, key=lambda w: w['Id'])
                if not any(w['__RowId'].endswith(x) for x in ('_H', '_O', '_Oct', '_S'))]
        out.append(dict(id=base['Id'], row=base['__RowId'], name=names.get(base['__RowId'], base['__RowId']), cls=cls,
                        speedType=st,
                        kits=kits, modes=modes))
        print(f"{out[-1]['name']:24} " + ' | '.join(f"{m['key']}: reach {m['reach']:.1f} flat {m['flatReach']:.1f} d0 {m['dmg'][0][1] if m['dmg'] else 0}" for m in modes), file=sys.stderr)
    out.sort(key=lambda w: w['id'])
    for w in out:
        if w['name'] == w['row'] or any(k['name'] == k['row'] for k in w['kits']):
            problems.append(f"{w['row']}: missing English name")
        for m in w['modes']:
            if not (m['dmg'] and 0 < m['reach'] < GRID[-1] and math.isfinite(m['reach'])):
                problems.append(f"{w['name']} / {m['key']}: no damage or implausible reach {m['reach']}")
    if problems:   # something new in this game version needs a code change before the page is rebuilt
        sys.exit('\n'.join(problems))
    vl = f'{int(VER[:-2])}.{VER[-2]}.{VER[-1]}'
    meta = dict(version=vl, targetRadius=TARGET_RADIUS, targetHeight=TARGET_HEIGHT, shotHeight=SHOT_HEIGHT, step=STEP)
    json.dump(dict(meta=meta, weapons=out), open(OUT, 'w'), separators=(',', ':'))
    print(len(out), 'weapons', file=sys.stderr)


if __name__ == '__main__':
    main()
