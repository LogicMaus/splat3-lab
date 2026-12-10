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


def splatling(name, p):
    w = p['WeaponParam']; mp = p['MoveParam']; dp = dict(p['DamageParam'])
    rb = col_r(p.get('CollisionParam'))
    rep = w.get('RepeatFrame', 4)
    if 'VariableMoveParam' in p:   # Ballpoint
        vmp = p['VariableMoveParam']; vdp = p.get('VariableDamageParam', dp)
        vrep = p.get('VariableShotParam', {}).get('RepeatFrame', rep)
        sw = p.get('VariableShotParam', {}).get('VariableInterpolatedFrame', 10)
        # long-range shots only come after a charge and the short-range opening (a quarter of the firing time)
        lr_first = round(w.get('ChargeFrame_Second', 100) / 4 + w.get('MaxShootingFrame_Second', 200) / 4)
        return [shooter_mode('long', 'Long range (keep firing)', vmp, vdp, rb, lr_first, vrep,
                             speed=vmp.get('SpawnSpeedFirstLastAndSecond', vmp.get('SpawnSpeed')),
                             extra=dict(windup=lr_first)),
                shooter_mode('short', 'Short range (opening shots)', mp, dp, rb, 1, rep,
                             speed=mp.get('SpawnSpeedFirstLastAndSecond', mp.get('SpawnSpeed')))]
    dpf = dict(dp)
    if dp.get('ValueFullChargeMax'): dpf['ValueMax'] = dp['ValueFullChargeMax']
    f1 = w.get('ChargeFrame_First', 1); f2 = w.get('ChargeFrame_Second', f1)   # full charge = end of the second ring
    d1 = w.get('MaxShootingFrame_First', 40); d2 = w.get('MaxShootingFrame_Second', d1)
    ss = mp.get('SpawnSpeed', 1); fls = mp.get('SpawnSpeedFirstLastAndSecond', ss)
    shots = max(1, round(d2 / rep))
    full = shooter_mode('charged', 'Fully charged', mp, dpf, rb, f2, rep, speed=fls, extra=dict(windup=f2, magazine=shots))
    return [full, splatling_enough(mp, dp, dpf, rb, rep, f1, f2, d1, d2, ss, fls, full)]


def splatling_enough(mp, dp, dpf, rb, rep, f1, f2, d1, d2, ss, fls, full):
    """A splatling can be let go at any point of its charge. Shot speed (so range) grows from SpawnSpeed to
    SpawnSpeedFirstLastAndSecond over the first ring (Inkipedia: Hydra 1.05 -> 2.4), firing time grows to
    MaxShootingFrame_First at the first ring and MaxShootingFrame_Second at full charge, and only a full charge
    gets ValueFullChargeMax. For every distance this picks the shortest charge that still splats in one burst.
    Rows carry that charge and its magazine as columns 5 and 6."""
    speed = lambda c: ss + (fls - ss) * min(c / f1, 1.0)
    dur = lambda c: d1 * c / f1 if c <= f1 else d1 + (d2 - d1) * (c - f1) / max(1, f2 - f1)
    mag = lambda c: max(1, round(dur(c) / rep))
    curves = {}
    def curve_for(c):
        key = (round(speed(c), 6), c == f2)
        if key not in curves:
            dd = dpf if c == f2 else dp; sp = speed(c)
            fn = lambda a: [P(sim(mp, sp, a), rb, lambda fr, d: falloff(dd, fr))]
            curves[key] = (evaluate(fn, ANGLES)[:3], evaluate(fn, [0])[:3])
        return curves[key]
    stk = lambda v: 1 if v >= 1000 else math.ceil(1000 / v - 1e-9)
    out = {}
    for aimed in (True, False):
        rows = []
        for i, g in enumerate(GRID):
            best = None
            for c in range(1, f2 + 1):
                bd, bf, ba = curve_for(c)[0 if aimed else 1]
                v = round(float(bd[i]), 1)
                if v <= 0: continue
                n = stk(v)
                if n > mag(c) and c < f2: continue
                t = c + (n - 1) * rep + float(bf[i])
                if best is None or t < best[0] - 1e-9: best = (t, c, v, float(bf[i]), ba[i])
            if best is None: break
            t, c, v, fr, a = best
            rows.append([float(g), v, round(fr, 1), (None if np.isnan(a) else int(a)) if aimed else None, c, mag(c)])
        out[aimed] = rows
    m = dict(full, key='enough', label='Charge just enough', dmg=out[True], dmgFlat=out[False],
             reach=full['reach'], flatReach=full['flatReach'])
    ws = [r[4] for r in out[True]]
    m.update(windup=f2, magazine=mag(f2), windupRange=[min(ws), max(ws)],
             note='Charged only as long as it takes to splat at each distance: a longer charge fires for longer and, up to the first ring, shoots farther.')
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
    levels = [('full', 'Full charge', mv['DistanceFullCharge'], dp['ValueFullCharge'], mv.get('SpawnSpeedFullCharge', 4.8), full),
              ('tap', 'Tap shot', mv['DistanceMinCharge'], dp['ValueMinCharge'], mv.get('SpawnSpeedMinCharge', 2.4), mn)]
    # a partial charge scales damage, distance and speed linearly from the tap shot to just before full charge
    # (Goo Tuber: 40 -> 130, so 100 at 50 frames, its first ring). Where a partial charge can reach 100,
    # add the shortest charge that does.
    vmin, vmax = dp['ValueMinCharge'], dp.get('ValueMaxCharge', dp['ValueMinCharge'])
    if vmax >= 1000 > vmin:
        c = mn + math.ceil((1000 - vmin) / (vmax - vmin) * (full - mn) - 1e-9)
        lerp = lambda a, b: a + (b - a) * (c - mn) / (full - mn)
        levels.insert(1, ('ring', 'First ring (100 damage)', lerp(mv['DistanceMinCharge'], mv.get('DistanceMaxCharge', mv['DistanceFullCharge'])),
                          max(1000, round(lerp(vmin, vmax))), lerp(mv.get('SpawnSpeedMinCharge', 2.4), mv.get('SpawnSpeedMaxCharge', 4.8)), c))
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
    return modes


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
    vertical = name == 'WeaponStringerExplosion'
    post = cp.get('PostDelayFrame', 10)
    modes = []
    # the data's Max/Mid/Min arrow angles go with no charge / first ring / full charge (the reverse of the
    # damage and speed names); a missing ArrowAngleMin is 0. Arrows leave ArrowMargin apart, and a negative
    # angle aims them inward, so they cross (Wellstring) before spreading again.
    for key, label, spd, dmg, ch, ang in [('full', 'Full charge', mp['SpawnSpeedMax'], dp.get('DirectHitDamageMax', 0), cp.get('ChargeFrameFullCharge', 60), sh.get('ArrowAngleMin', 0)),
                                          ('partial', 'Partial charge', mp.get('SpawnSpeedMid', mp['SpawnSpeedMax']), dp.get('DirectHitDamageMid', dp.get('DirectHitDamageMin', 0)), cp.get('ChargeFrameMidCharge', 30), sh.get('ArrowAngleMid', sh.get('ArrowAngleMax', 8)))]:
        ks = sorted((i - (n - 1) / 2 for i in range(n)), key=abs)   # arrow slots, centre first
        # (start offset, angle): the outer arrows tilt by the full angle, so the fan spans twice it. This wider
        # reading matches play (Wellstring: all 5 meet at the first ring, far apart again at full charge).
        arrows = [(k * margin, ang * k / ((n - 1) / 2) if n > 1 else 0) for k in ks]

        def fn(a, spd=spd, dmg=dmg, arrows=arrows):
            v = lambda val: lambda fr, d: np.full_like(d, val, dtype=float)
            if vertical:
                return [P(sim(mp, spd, a + o, h=SHOT_HEIGHT + x), rb, v(dmg)) for x, o in arrows]
            return [P(sim(mp, spd, a), rb, v(dmg), ha=o, hx=x) for x, o in arrows]
        modes.append(make_mode(key, label, fn, ch, ch + post,
                               dict(kind='stringer', arrows=n,
                                    note=f'{n} arrows fan out {"vertically" if vertical else "horizontally"}; damage counts arrows still overlapping the target. Delayed arrow explosions are not counted.')))
    return modes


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
