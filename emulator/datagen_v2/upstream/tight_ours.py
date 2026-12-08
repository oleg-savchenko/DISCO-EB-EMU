#!/usr/bin/env python3
"""Our fork's P(k) for the first N test cosmologies at a chosen tolerance (DG2_RTOL env var,
default 1e-4), for the convergence / CLASS comparison. Run in the discoeb env (crun)."""
import os
import sys
import time
import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common as C

n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
theta, k_h, _, _ = C.load_test(n)
s = C.Rodas5Flex(mode="lu")
f = jax.jit(jax.vmap(lambda t: C.logpk_steps(t, jnp.asarray(k_h), s)))
t0 = time.time()
lp, st = [np.asarray(x) for x in f(jnp.asarray(theta))]
np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results",
                      f"ours_rtol{C.RTOL:g}_{n}.npz"), log10_pk=lp, steps=st)
print(f"ours rtol={C.RTOL:g}: {n} cosmologies in {time.time() - t0:.1f} s, "
      f"max steps {st.max()} (max_steps {C.MAX_STEPS})")
