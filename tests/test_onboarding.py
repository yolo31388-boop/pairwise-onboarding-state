import pytest
import mobile.onboarding as mod

CASES = [
    ("obd_resume_step", (1,)),
    ("obd_multi_device", (1,)),
    ("obd_version_replay", (1,)),
    ("obd_skip_visibility", (1,)),
    ("obd_layer_order", (1,)),
    ("obd_completion_atomic", (1,)),
    ("load_onboarding", (1,)),
    ("build_onboarding", (1,)),
    ("render_onboarding", (1,)),
    ("validate_onboarding", (1,)),
    ("metrics_onboarding", (1,)),
    ("audit_onboarding", (1,)),
    ("fallback_onboarding", (1,)),
    ("determinism_onboarding", (1,)),
    ("replay_onboarding", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
