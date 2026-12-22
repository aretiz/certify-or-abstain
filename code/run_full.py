import sys, time
sys.set_int_max_str_digits(0)
from certify import *
from fullnull import cutting_plane
contracts = {"baseline": (F(1,40), F(3,40), F(1,20), F(1,100)),
             "alpha05":  (F(1,40), F(3,40), F(1,20), F(1,20)),
             "narrow":   (F(3,100), F(7,100), F(1,20), F(1,100)),
             "wide":     (F(1,50), F(2,25), F(1,20), F(1,100))}
N0 = {("baseline",5):1498,("baseline",4):1518,("baseline",3):7958,("baseline",2):8173,
      ("alpha05",5):768,("alpha05",4):774,("alpha05",3):1589,("alpha05",2):1648,
      ("narrow",5):2277,("narrow",4):2311,("narrow",3):11737,("narrow",2):12002,
      ("wide",5):1078,("wide",4):1090,("wide",3):5832,("wide",2):6021}
for spec in sys.argv[1:]:
    name, r = spec.split(":"); r = int(r); L, U, p0, a = contracts[name]; N = N0[(name, r)]
    t = time.time()
    lc = lower_certificate(N - 1, r, L, U, p0, a)          # boundary laws suffice
    print(f"{name} r={r}: LOWER N={N-1} ok={lc['ok']} bound={float(lc['bound']):.8f}", flush=True)
    to_json(lc, f"certs/{name}_r{r}_lower_N{N-1}.json")
    for NN in [N, N + 1, N + 2, N + 3]:
        res = None
        for kap in (2e-5, 2e-6, 4e-7):
            Qc, Vc, _ = cutting_plane(NN, r, L, U, p0, a, kappa=kap)
            for rep in range(6):
                uc = upper_certificate(NN, r, L, U, p0, a, kappa=kap, Q=Qc)
                if uc['ok'] or not uc.get('failed'): break
                # add the local maximiser of the worst-case size on the failing interval, then re-optimise
                from fullnull import local_max
                from momentlp import ff_matrix
                fa, fb = uc['failed'][0]
                qstar, vstar = local_max(uc['phi_float'], ff_matrix(NN, r), float(fa), float(fb))
                qr = F(round(qstar * 10**7), 10**7)
                if qr in Qc: break
                Qc = Qc + [qr]
                Qc, Vc, _ = cutting_plane(NN, r, L, U, p0, a, Q0=Qc, kappa=kap)
            if uc['ok']: break
            if 'retention' not in uc.get('reason', ''): break
        ints = sorted(float(q) for q in Qc if q not in (L, U))
        print(f"{name} r={r}: UPPER N={NN} ok={uc['ok']} |Q|={len(Qc)} interior={ints} " + (f"retention={float(uc['retention']):.7f} pieces={len(uc['pieces'])} kappa={kap}" if uc['ok'] else uc.get('reason','cover failed')), flush=True)
        if uc['ok']:
            to_json(uc, f"certs/{name}_r{r}_upper_N{NN}.json"); break
    print(f"== {name} r={r} done in {time.time()-t:.0f}s", flush=True)
