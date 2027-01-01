"""Smoke test of an installed package: python smoke.py <model dir>."""

import os
import sys

import heme

assert "HEME_LIB" not in os.environ
assert "site-packages" in heme.__file__, heme.__file__
with heme.Model(sys.argv[1]) as model:
    ids = model.encode("the model")
    assert model.decode(ids) == "the model"
    assert len(model.logits(ids)) == model.info["vocab"]
    assert model.generate("The ", 8)
print("ok", heme.__file__)
