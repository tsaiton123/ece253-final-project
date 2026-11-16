"""Line-by-line NumPy transcription of the authors' released septRelSmo.m, used only as a test oracle.
The MATLAB demo (Li and Brown, CVPR 2014) asks to be cited when adapted; it was not run in this repository."""
import numpy as np

def septrelsmo(I, lam, lb, hb, thr=0.05, iterations=3):
    N, M, D = I.shape
    fx = np.zeros((N, M)); fx[0, 0], fx[0, 1] = 1, -1
    fy = np.zeros((N, M)); fy[0, 0], fy[1, 0] = 1, -1
    f3 = np.zeros((N, M)); f3[0, 0] = 4; f3[0, 1] = f3[0, -1] = f3[1, 0] = f3[-1, 0] = -1
    otfFx, otfFy, otfL = np.fft.fft2(fx), np.fft.fft2(fy), np.fft.fft2(f3)
    Normin1 = (np.abs(otfL) ** 2)[..., None] * np.fft.fft2(I, axes=(0, 1))
    Den1 = (np.abs(otfL) ** 2)[..., None]
    Den2 = (np.abs(otfFx) ** 2 + np.abs(otfFy) ** 2)[..., None]
    eps = 1e-16
    L1 = I.copy()
    for i in range(1, iterations + 1):
        beta = 2 ** (i - 1) / thr
        Den = lam * Den1 + beta * Den2
        gFx = np.roll(L1, -1, axis=1) - L1          # forward difference, circular
        gFy = np.roll(L1, -1, axis=0) - L1
        gFx[np.broadcast_to((np.abs(gFx).sum(2) < 1 / beta)[..., None], gFx.shape)] = 0
        gFy[np.broadcast_to((np.abs(gFy).sum(2) < 1 / beta)[..., None], gFy.shape)] = 0
        Normin2 = (np.roll(gFx, 1, axis=1) - gFx) + (np.roll(gFy, 1, axis=0) - gFy)
        FL1 = (lam * Normin1 + beta * np.fft.fft2(Normin2, axes=(0, 1))) / (Den + eps)
        L1 = np.fft.ifft2(FL1, axes=(0, 1)).real
        for c in range(D):
            t = L1[..., c]
            for _ in range(500):
                dt = (t[t < lb[..., c]].sum() + t[t > hb[..., c]].sum()) * 2 / t.size
                t = t - dt
                if abs(dt) < 1 / t.size:
                    break
            L1[..., c] = t
        L1 = np.where(L1 < lb, lb, L1)
        L1 = np.where(L1 > hb, hb, L1)
    return L1, I - L1
