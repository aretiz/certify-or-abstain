import sys, time
sys.set_int_max_str_digits(0)
from certify import *
from fullnull import cutting_plane, local_max
from momentlp import ff_matrix
contracts = {"baseline": (F(1,40), F(3,40), F(1,20), F(1,100)), "alpha05": (F(1,40), F(3,40), F(1,20), F(1,20)),
             "narrow": (F(3,100), F(7,100), F(1,20), F(1,100)), "wide": (F(1,50), F(2,25), F(1,20), F(1,100))}
name, r, NN = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); L, U, p0, a = contracts[name]
t = time.time()
for kap in (2e-6, 4e-7, 1e-7):
    Qc, Vc, _ = cutting_plane(NN, r, L, U, p0, a, kappa=kap)
    for rep in range(6):
        uc = upper_certificate(NN, r, L, U, p0, a, kappa=kap, Q=Qc)
        if uc['ok'] or not uc.get('failed'): break
        fa, fb = uc['failed'][0]
        qstar, vstar = local_max(uc['phi_float'], ff_matrix(NN, r), float(fa), float(fb))
        print(f"   failing interval [{float(fa):.6g},{float(fb):.6g}] local max {vstar:.6g} at {qstar:.6g}", flush=True)
        qr = F(round(qstar * 10**7), 10**7)
        if qr in Qc: break
        Qc = Qc + [qr]; Qc, Vc, _ = cutting_plane(NN, r, L, U, p0, a, Q0=Qc, kappa=kap)
    print(f"{name} r={r} N={NN} kappa={kap}: ok={uc['ok']} " + (f"retention={float(uc['retention']):.7f} pieces={len(uc['pieces'])}" if uc['ok'] else uc.get('reason','cover failed')), flush=True)
    if uc['ok']:
        to_json(uc, f"certs/{name}_r{r}_upper_N{NN}.json"); break
print(f"done {time.time()-t:.0f}s")
