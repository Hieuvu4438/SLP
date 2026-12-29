from audit_setup import fk


import audit_v6_face_hybrid as audit

meta = audit.load_eval_meta()
original = audit.fit_face_hybrid


def without_mask(*args, **kwargs):
    kwargs.pop("external_occ", None)
    return original(*args, **kwargs)


# Same corruption and seed for both runs. Only the last row is modified.
for supplied in [False, True]:
    print("Supplied synthetic mask:", supplied, flush=True)
    audit.fit_face_hybrid = original if supplied else without_mask
    audit.eval_sgnify_faceocc_hybrid(fk, meta)
audit.eval_ehf_all(fk, meta)
