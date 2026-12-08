"""
Overnight review (2026-10-08) -- real privacy-accounting bug in the RQ3 /
DP-SGD resume path (fl/run_rq3.py + fl/dp_local_train.py).

CPU-only, no GPU, no BiomedCLIP, no real training: this exercises Opacus's
accountant object directly with synthetic (noise_multiplier, sample_rate)
step calls, which is the exact level the bug lives at.

The bug: `run_rq3.py::run()` builds each client's Opacus `PrivacyEngine`
fresh via `make_dp_client()` every time the script starts (see
dp_local_train.py's `make_dp_client`), including on a resume. The resume
path restores `global_state` and `history` from the checkpoint, but NOT
the PrivacyEngine's accountant step history -- so a client whose process
died and was relaunched (the real, documented case: CHECKLIST.md's RQ3
section says the epsilon=8 run's "first real round ... resumes from
round 2") starts its post-resume accountant from zero. The final
`engine.get_epsilon(TARGET_DELTA)` reported at the end of the run (and
saved into `fl_rq3_eps8_final.pth` as `epsilon_real_final`) therefore only
reflects the rounds trained AFTER the resume, silently UNDERCOUNTING the
true cumulative privacy loss -- the opposite direction of a safe error.

This test proves two things:
1. (bug) Recreating the accountant mid-sequence (today's behavior) gives
   a lower, wrong epsilon than one continuous accountant over the same
   real step history.
2. (fix) Persisting `engine.accountant.state_dict()` across the
   simulated resume and restoring it via `load_state_dict()` -- the fix
   applied to dp_local_train.py / run_rq3.py in this same commit --
   recovers the correct, continuous epsilon.

Does not affect tonight's running GPU job: the seed-variance chain
(run_experiment.py, run_phase3.py) never touches dp_local_train.py or
Opacus at all. This only affects the already-completed RQ3 sweep's
reported epsilon numbers (specifically the epsilon=8 arm, the one
checklist entry that documents an actual resume) -- see
OVERNIGHT_REVIEW_2026-10-08.md for why the historical numbers were left
alone rather than retroactively rewritten.
"""
from opacus.accountants import create_accountant

NOISE_MULTIPLIER = 1.1
SAMPLE_RATE = 0.05
DELTA = 1e-5
STEPS_ROUND_1 = 40
STEPS_ROUND_2 = 40
STEPS_ROUND_3 = 40


def _continuous_epsilon():
    """One real PrivacyEngine-equivalent accountant, never discarded --
    the privacy-correct ground truth for 3 rounds of real training."""
    acct = create_accountant("rdp")
    for _ in range(STEPS_ROUND_1):
        acct.step(noise_multiplier=NOISE_MULTIPLIER, sample_rate=SAMPLE_RATE)
    for _ in range(STEPS_ROUND_2):
        acct.step(noise_multiplier=NOISE_MULTIPLIER, sample_rate=SAMPLE_RATE)
    for _ in range(STEPS_ROUND_3):
        acct.step(noise_multiplier=NOISE_MULTIPLIER, sample_rate=SAMPLE_RATE)
    return acct.get_epsilon(delta=DELTA)


def _resume_without_restoring_accountant_state():
    """Today's bug: round 1 runs on one PrivacyEngine's accountant, the
    process then 'dies' and is relaunched for rounds 2-3 with a BRAND NEW
    accountant (make_dp_client() builds a fresh PrivacyEngine with no
    knowledge of round 1's real noise history) -- the exact shape of
    run_rq3.py's resume path before this commit's fix."""
    acct_before_resume = create_accountant("rdp")
    for _ in range(STEPS_ROUND_1):
        acct_before_resume.step(noise_multiplier=NOISE_MULTIPLIER, sample_rate=SAMPLE_RATE)
    # process "dies" here -- acct_before_resume is discarded, nothing is persisted

    acct_after_resume = create_accountant("rdp")  # make_dp_client() rebuilds fresh
    for _ in range(STEPS_ROUND_2):
        acct_after_resume.step(noise_multiplier=NOISE_MULTIPLIER, sample_rate=SAMPLE_RATE)
    for _ in range(STEPS_ROUND_3):
        acct_after_resume.step(noise_multiplier=NOISE_MULTIPLIER, sample_rate=SAMPLE_RATE)
    return acct_after_resume.get_epsilon(delta=DELTA)


def _resume_with_accountant_state_persisted():
    """The fix: persist accountant.state_dict() before the (simulated)
    death, restore it via load_state_dict() on the fresh accountant after
    resume -- matches dp_local_train.get_accountant_state /
    load_accountant_state added in this commit."""
    acct_before_resume = create_accountant("rdp")
    for _ in range(STEPS_ROUND_1):
        acct_before_resume.step(noise_multiplier=NOISE_MULTIPLIER, sample_rate=SAMPLE_RATE)
    saved_state = acct_before_resume.state_dict()  # what the fixed checkpoint now stores

    acct_after_resume = create_accountant("rdp")
    acct_after_resume.load_state_dict(saved_state)  # what the fixed resume path now restores
    for _ in range(STEPS_ROUND_2):
        acct_after_resume.step(noise_multiplier=NOISE_MULTIPLIER, sample_rate=SAMPLE_RATE)
    for _ in range(STEPS_ROUND_3):
        acct_after_resume.step(noise_multiplier=NOISE_MULTIPLIER, sample_rate=SAMPLE_RATE)
    return acct_after_resume.get_epsilon(delta=DELTA)


def test_losing_accountant_state_across_a_resume_undercounts_epsilon():
    """Proves the bug: a resume that discards accountant history reports
    a LOWER (falsely better) epsilon than the real continuous one."""
    true_eps = _continuous_epsilon()
    buggy_eps = _resume_without_restoring_accountant_state()
    assert buggy_eps < true_eps, (
        f"expected the no-restore resume path to UNDERCOUNT epsilon "
        f"(buggy={buggy_eps}, true={true_eps}) -- if this fails, the "
        f"premise of this test (and the real bug it documents) needs "
        f"re-checking, not just the assertion."
    )
    # same number as 2 continuous rounds alone (round 1's contribution is
    # fully and silently lost, not merely diminished)
    two_round_only = create_accountant("rdp")
    for _ in range(STEPS_ROUND_2):
        two_round_only.step(noise_multiplier=NOISE_MULTIPLIER, sample_rate=SAMPLE_RATE)
    for _ in range(STEPS_ROUND_3):
        two_round_only.step(noise_multiplier=NOISE_MULTIPLIER, sample_rate=SAMPLE_RATE)
    assert buggy_eps == two_round_only.get_epsilon(delta=DELTA)


def test_persisting_accountant_state_across_a_resume_recovers_true_epsilon():
    """Proves the fix: persisting + restoring accountant.state_dict()
    across the resume reproduces the real continuous-run epsilon exactly."""
    true_eps = _continuous_epsilon()
    fixed_eps = _resume_with_accountant_state_persisted()
    assert fixed_eps == true_eps


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
