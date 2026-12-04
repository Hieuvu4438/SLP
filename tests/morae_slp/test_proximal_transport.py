import torch

from configs.experiments.morae_slp.build_proximal_oof import input_folds
from methods.morae_slp.proximal_transport import replace_proximal, transport_proximal, wrist_parents
from methods.race_sign.rotations import axis_angle_to_matrix


def test_global_wrist_labels_survive_the_proximal_intervention():
    poses = torch.randn(3, 16, 133, dtype=torch.float64) * 0.6
    delta = torch.randn(3, 16, 6, 3, dtype=poses.dtype) * 0.2
    mean, std = torch.zeros(133, dtype=poses.dtype), torch.ones(133, dtype=poses.dtype)
    global_mode = transport_proximal(poses, delta, mean, std, preserve_global=True)
    local_mode = transport_proximal(poses, delta, mean, std, preserve_global=False)
    torch.testing.assert_close(global_mode[..., :24], local_mode[..., :24])
    torch.testing.assert_close(global_mode[..., 30:], poses[..., 30:])
    torch.testing.assert_close(local_mode[..., 24:], poses[..., 24:])

    def world(sequence):
        r = axis_angle_to_matrix(sequence[..., :30].unflatten(-1, (10, 3)))
        return wrist_parents(r) @ r[..., [8, 9], :, :]

    torch.testing.assert_close(world(global_mode), world(poses))
    assert (world(local_mode) - world(poses)).abs().mean().item() > 0.05


def test_new_proximal_motion_preserves_global_wrist_and_local_fingers():
    pose = torch.randn(3, 8, 133, dtype=torch.float64) * 0.4
    donor = torch.randn_like(pose) * 0.2
    mean, std = torch.zeros(133, dtype=pose.dtype), torch.ones(133, dtype=pose.dtype)
    changed = replace_proximal(pose, donor, mean, std, preserve_global=True)
    torch.testing.assert_close(changed[..., :24], donor[..., :24])
    torch.testing.assert_close(changed[..., 120:], donor[..., 120:])
    torch.testing.assert_close(changed[..., 30:120], pose[..., 30:120])
    a, b = [axis_angle_to_matrix(x[..., :30].unflatten(-1, (10, 3))) for x in (pose, changed)]
    torch.testing.assert_close(wrist_parents(a) @ a[..., [8, 9], :, :],
                               wrist_parents(b) @ b[..., [8, 9], :, :])


def test_cross_fitting_keeps_connected_caption_and_gloss_groups_together():
    rows = [
        {"text": "A", "gloss": "1"},
        {"text": " a ", "gloss": "2"},
        {"text": "B", "gloss": "2"},
        {"text": "C", "gloss": "3"},
        {"text": "D", "gloss": "4"},
    ]
    folds = input_folds(rows)
    assert folds[0] == folds[1] == folds[2]
    assert folds[0] != folds[3] == folds[4]
