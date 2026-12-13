"""Отладка нормировки DoG-движка: сравниваем варианты нормализации."""
import numpy as np
import torch
import torch.nn.functional as F
import cv2, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xray_loupe.demo import make_weld_frame
from xray_loupe.engines.fast import _sep_gauss, _box, DOG_SCALES, estimate_weld_band, Detection

def gray_of(frame):
    g = frame.astype(np.float32)
    return (0.299*g[:,:,0]+0.587*g[:,:,1]+0.114*g[:,:,2])/255.0

def variants(frame, sens=0.5, min_px=6):
    gray = gray_of(frame)
    band = estimate_weld_band(gray)
    x = torch.from_numpy(np.ascontiguousarray(gray))[None,None]
    band_t = torch.from_numpy(np.ascontiguousarray(band))[None,None]
    h, w = gray.shape
    T = 4.0 + 8.0*(1.0-sens)

    dogs, zmaps = [], {}
    band_hard = (band_t > 0.9)
    for s1, s2 in DOG_SCALES:
        dog = (_sep_gauss(x, s1) - _sep_gauss(x, s2))
        dogs.append(dog)
        # --- A: глобальная median/MAD внутри валика
        vals = dog.flatten()[band_hard.flatten()]
        med = vals.median()
        mad = (vals - med).abs().median()
        sig = 1.4826*mad + 1e-4
        zA = ((dog - med)/sig)
        # --- C: локальная mean/std(41) с предварительным clamp по 4*MAD
        cl = torch.clamp(dog, -4*sig, 4*sig)
        mu = _box(cl, 41); var = _box(cl*cl, 41) - mu*mu
        std = torch.sqrt(torch.clamp(var, min=1e-8))
        zC = (dog - mu)/std
        # --- B: текущая локальная mean/std(21)
        mu2 = _box(dog, 21); var2 = _box(dog*dog, 21) - mu2*mu2
        std2 = torch.sqrt(torch.clamp(var2, min=1e-8))
        zB = (dog - mu2)/std2
        zmaps.setdefault('A', []).append(zA)
        zmaps.setdefault('B', []).append(zB)
        zmaps.setdefault('C', []).append(zC)
        print(f"  scale {s1}/{s2}: med={med:.4f} mad={mad:.5f} sig={sig:.5f}")

    # объединение масштабов по |z|
    out = {}
    for name, zs in zmaps.items():
        zabs = torch.zeros_like(x); signed = torch.zeros_like(x)
        for z in zs:
            z = z * (0.3 + 0.7*band_t)
            upd = z.abs() > zabs
            signed = torch.where(upd, z, signed)
            zabs = torch.maximum(zabs, z.abs())
        out[name] = (signed[0,0].numpy(), zabs[0,0].numpy())
    return out, band, T, (h, w)

def cc_dets(wabs, signed_np, T, min_px, shape):
    binary = (wabs > T).astype(np.uint8)
    binary = cv2.dilate(binary, np.ones((3,3),np.uint8))
    binary = cv2.erode(binary, np.ones((3,3),np.uint8))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    dets = []
    h, w = shape
    for i in range(1, num):
        x0,y0,bw,bh,area = stats[i]
        if area < min_px or bw > 0.6*w or bh > 0.6*h: continue
        comp = labels[y0:y0+bh, x0:x0+bw]==i
        mz = float(signed_np[y0:y0+bh, x0:x0+bw][comp].mean())
        peak = float(wabs[y0:y0+bh, x0:x0+bw][comp].max())
        dets.append((x0,y0,bw,bh,round(mz,1),round(peak,1),area))
    return dets

def hit_count(dets, gt, tol=14):
    hit = 0
    for cx, cy, kind in gt:
        if any(abs((x0+bw//2)-cx) <= max(tol, bw) and abs((y0+bh//2)-cy) <= max(tol, bh) for x0,y0,bw,bh,*_ in dets):
            hit += 1
    return hit

for mode, seed in (("pores",101),("inclusions",102),("crack",103),("clean",777)):
    frame, gt = make_weld_frame(512, 384, seed=seed, defect=mode)
    print(f"\n=== {mode} (gt={len(gt)}) ===")
    out, band, T, shape = variants(frame)
    for name, (signed_np, wabs) in out.items():
        dets = cc_dets(wabs, signed_np, T, 6, shape)
        print(f"  вариант {name}: T={T:.1f} находок={len(dets)} hit={hit_count(dets, gt)}")
        for d in dets[:8]:
            print("     ", d)
