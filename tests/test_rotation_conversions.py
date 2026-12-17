# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import itertools
import math
import unittest
from typing import Optional, Union

import numpy as np
import torch
from pytorch3d.transforms.rotation_conversions import (
    axis_angle_to_matrix,
    axis_angle_to_quaternion,
    euler_angles_to_matrix,
    matrix_to_axis_angle,
    matrix_to_euler_angles,
    matrix_to_quaternion,
    matrix_to_rotation_6d,
    quaternion_apply,
    quaternion_invert,
    quaternion_multiply,
    quaternion_raw_multiply,
    quaternion_to_axis_angle,
    quaternion_to_matrix,
    random_quaternions,
    random_rotation,
    random_rotations,
    rotation_6d_to_matrix,
)

from .common_testing import TestCaseMixin


class TestRandomRotation(unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        torch.manual_seed(1)

    def test_random_rotation_invariant(self):
        """The image of the x-axis isn't biased among quadrants."""
        N = 1000
        base = random_rotation()
        quadrants = list(itertools.product([False, True], repeat=3))

        matrices = random_rotations(N)
        transformed = torch.matmul(base, matrices)
        transformed2 = torch.matmul(matrices, base)

        for k, results in enumerate([matrices, transformed, transformed2]):
            counts = {i: 0 for i in quadrants}
            for j in range(N):
                counts[tuple(i.item() > 0 for i in results[j, 0])] += 1
            average = N / 8.0
            counts_tensor = torch.tensor(list(counts.values()))
            chisquare_statistic = torch.sum(
                (counts_tensor - average) * (counts_tensor - average) / average
            )
            # The 0.1 significance level for chisquare(8-1) is
            # scipy.stats.chi2(7).ppf(0.9) == 12.017.
            self.assertLess(chisquare_statistic, 12, (counts, chisquare_statistic, k))


class TestRotationConversion(TestCaseMixin, unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        torch.manual_seed(1)

    def test_from_quat(self):
        """quat -> mtx -> quat"""
        data = random_quaternions(13, dtype=torch.float64)
        mdata = matrix_to_quaternion(quaternion_to_matrix(data))
        self._assert_quaternions_close(data, mdata)

    def test_to_quat(self):
        """mtx -> quat -> mtx"""
        data = random_rotations(13, dtype=torch.float64)
        mdata = quaternion_to_matrix(matrix_to_quaternion(data))
        self.assertClose(data, mdata)

    def test_quat_grad_exists(self):
        """Quaternion calculations are differentiable."""
        rotation = random_rotation()
        rotation.requires_grad = True
        modified = quaternion_to_matrix(matrix_to_quaternion(rotation))
        [g] = torch.autograd.grad(modified.sum(), rotation)
        self.assertTrue(torch.isfinite(g).all())

    def _tait_bryan_conventions(self):
        return map("".join, itertools.permutations("XYZ"))

    def _proper_euler_conventions(self):
        letterpairs = itertools.permutations("XYZ", 2)
        return (l0 + l1 + l0 for l0, l1 in letterpairs)

    def _all_euler_angle_conventions(self):
        return itertools.chain(
            self._tait_bryan_conventions(), self._proper_euler_conventions()
        )

    def test_conventions(self):
        """The conventions listings have the right length."""
        all = list(self._all_euler_angle_conventions())
        self.assertEqual(len(all), 12)
        self.assertEqual(len(set(all)), 12)

    def test_from_euler(self):
        """euler -> mtx -> euler"""
        n_repetitions = 10
        # tolerance is how much we keep the middle angle away from the extreme
        # allowed values which make the calculation unstable (Gimbal lock).
        tolerance = 0.04
        half_pi = math.pi / 2
        data = torch.zeros(n_repetitions, 3)
        data.uniform_(-math.pi, math.pi)

        data[:, 1].uniform_(-half_pi + tolerance, half_pi - tolerance)
        for convention in self._tait_bryan_conventions():
            matrices = euler_angles_to_matrix(data, convention)
            mdata = matrix_to_euler_angles(matrices, convention)
            self.assertClose(data, mdata)

        data[:, 1] += half_pi
        for convention in self._proper_euler_conventions():
            matrices = euler_angles_to_matrix(data, convention)
            mdata = matrix_to_euler_angles(matrices, convention)
            self.assertClose(data, mdata)

    def test_to_euler(self):
        """mtx -> euler -> mtx"""
        data = random_rotations(13, dtype=torch.float64)
        for convention in self._all_euler_angle_conventions():
            euler_angles = matrix_to_euler_angles(data, convention)
            mdata = euler_angles_to_matrix(euler_angles, convention)
            self.assertClose(data, mdata)
            self.assertTrue((euler_angles.abs() <= math.pi).all())
            central_angles = euler_angles[:, 1]
            if convention[0] == convention[2]:
                self.assertTrue((central_angles >= 0).all())
            else:
                self.assertTrue((central_angles.abs() <= math.pi / 2).all())

    def test_to_euler_integer_input(self):
        """Integer matrices are promoted to floating point."""
        for convention in self._all_euler_angle_conventions():
            euler_angles = matrix_to_euler_angles(
                torch.eye(3, dtype=torch.long), convention
            )
            self.assertClose(euler_angles, torch.zeros(3))

    def test_to_euler_gimbal_lock(self):
        """mtx -> euler -> mtx when the middle angle is at gimbal lock"""
        angles = torch.tensor([0.0, 0.5, -2.0, math.pi], dtype=torch.float64)
        first, third = torch.meshgrid(angles, angles, indexing="ij")
        first, third = first.flatten(), third.flatten()
        for convention in self._all_euler_angle_conventions():
            if convention[0] == convention[2]:
                middle_angles = [0.0, math.pi]
            else:
                middle_angles = [math.pi / 2, -math.pi / 2]
            for middle, (dtype, atol) in itertools.product(
                middle_angles, [(torch.float64, 1e-8), (torch.float32, 1e-6)]
            ):
                data = torch.stack([first, torch.full_like(first, middle), third], -1)
                matrices = euler_angles_to_matrix(data.to(dtype), convention)
                euler_angles = matrix_to_euler_angles(matrices, convention)
                self.assertClose(
                    euler_angles_to_matrix(euler_angles, convention),
                    matrices,
                    atol=atol,
                )
                self.assertClose(
                    euler_angles[:, 2], torch.zeros_like(first, dtype=dtype)
                )

    def test_to_euler_near_gimbal_lock(self):
        """mtx -> euler -> mtx to machine precision close to gimbal lock"""
        distances = torch.tensor([1e-2, 1e-4, 1e-6, 1e-8, 1e-12], dtype=torch.float64)
        other = euler_angles_to_matrix(
            torch.tensor([0.3, 0.2, -0.4], dtype=torch.float64), "XYZ"
        )
        for convention in self._all_euler_angle_conventions():
            if convention[0] == convention[2]:
                middle = torch.cat([distances, math.pi - distances])
            else:
                middle = torch.cat([math.pi / 2 - distances, distances - math.pi / 2])
            data = torch.stack(
                [torch.full_like(middle, 0.7), middle, torch.full_like(middle, -1.1)],
                -1,
            )
            matrices = euler_angles_to_matrix(data, convention)
            for dtype, atol in [(torch.float64, 1e-14), (torch.float32, 1e-6)]:
                # A product computed in dtype, as an input whose entries all
                # carry rounding errors.
                product = other.to(dtype) @ (other.T @ matrices).to(dtype)
                for m in [matrices.to(dtype), product]:
                    euler_angles = matrix_to_euler_angles(m, convention)
                    self.assertClose(
                        euler_angles_to_matrix(euler_angles.double(), convention),
                        m.double(),
                        atol=atol,
                        rtol=0.0,
                    )

    def test_euler_grad_at_gimbal_lock(self):
        """Euler angle gradients are finite at gimbal lock, such as the identity."""
        for convention in self._all_euler_angle_conventions():
            if convention[0] == convention[2]:
                data = torch.tensor(
                    [[0.0, 0.0, 0.0], [0.5, 0.0, -2.0]], dtype=torch.float64
                )
                rounded_data = torch.tensor([[0.0, math.pi, 0.0]], dtype=torch.float64)
            else:
                data = torch.zeros(0, 3, dtype=torch.float64)
                rounded_data = torch.tensor(
                    [[0.0, math.pi / 2, 0.0], [0.0, -math.pi / 2, 0.0]],
                    dtype=torch.float64,
                )
            # Rounding gives the exact zeros of rotations by multiples of 90 degrees.
            matrices = torch.cat(
                [
                    euler_angles_to_matrix(data, convention),
                    euler_angles_to_matrix(rounded_data, convention).round(),
                ]
            )
            matrices.requires_grad = True
            euler_angles = matrix_to_euler_angles(matrices, convention)
            (grad,) = torch.autograd.grad(euler_angles.sum(), matrices)
            self.assertTrue(torch.isfinite(grad).all())

    def test_euler_grad_exists(self):
        """Euler angle calculations are differentiable."""
        rotation = random_rotation(dtype=torch.float64)
        rotation.requires_grad = True
        for convention in self._all_euler_angle_conventions():
            euler_angles = matrix_to_euler_angles(rotation, convention)
            mdata = euler_angles_to_matrix(euler_angles, convention)
            [g] = torch.autograd.grad(mdata.sum(), rotation)
            self.assertTrue(torch.isfinite(g).all())

    def test_quaternion_multiplication(self):
        """Quaternion and matrix multiplication are equivalent."""
        a = random_quaternions(15, torch.float64).reshape((3, 5, 4))
        b = random_quaternions(21, torch.float64).reshape((7, 3, 1, 4))
        ab = quaternion_multiply(a, b)
        self.assertEqual(ab.shape, (7, 3, 5, 4))
        a_matrix = quaternion_to_matrix(a)
        b_matrix = quaternion_to_matrix(b)
        ab_matrix = torch.matmul(a_matrix, b_matrix)
        ab_from_matrix = matrix_to_quaternion(ab_matrix)
        self._assert_quaternions_close(ab, ab_from_matrix)

    def test_matrix_to_quaternion_corner_case(self):
        """Check no bad gradients from sqrt(0)."""
        matrix = torch.eye(3, requires_grad=True)
        target = torch.Tensor([0.984808, 0, 0.174, 0])

        optimizer = torch.optim.Adam([matrix], lr=0.05)
        optimizer.zero_grad()
        q = matrix_to_quaternion(matrix)
        loss = torch.sum((q - target) ** 2)
        loss.backward()
        optimizer.step()

        self.assertClose(matrix, matrix, msg="Result has non-finite values")
        delta = 1e-2
        self.assertLess(
            matrix.trace(),
            3.0 - delta,
            msg="Identity initialisation unchanged by a gradient step",
        )

    def test_matrix_to_quaternion_by_pi(self):
        # We check that rotations by pi around each of the 26
        # nonzero vectors containing nothing but 0, 1 and -1
        # are mapped to the right quaternions.
        # This is representative across the directions.
        options = [0.0, -1.0, 1.0]
        axes = [
            torch.tensor(vec)
            for vec in itertools.islice(  # exclude [0, 0, 0]
                itertools.product(options, options, options), 1, None
            )
        ]

        axes = torch.nn.functional.normalize(torch.stack(axes), dim=-1)
        # Rotation by pi around unit vector x is given by
        # the matrix 2 x x^T - Id.
        R = 2 * torch.matmul(axes[..., None], axes[..., None, :]) - torch.eye(3)
        quats_hat = matrix_to_quaternion(R)
        R_hat = quaternion_to_matrix(quats_hat)
        self.assertClose(R, R_hat, atol=1e-3)

    def test_from_axis_angle(self):
        """axis_angle -> mtx -> axis_angle"""
        n_repetitions = 20
        data = torch.rand(n_repetitions, 3)
        matrices = axis_angle_to_matrix(data)
        self.assertClose(data, matrix_to_axis_angle(matrices), atol=2e-6)
        self.assertClose(data, matrix_to_axis_angle(matrices, fast=True), atol=2e-6)
        matrices = axis_angle_to_matrix(data, fast=True)
        mdata = matrix_to_axis_angle(matrices)
        self.assertClose(data, mdata, atol=2e-6)

    def test_from_axis_angle_has_grad(self):
        n_repetitions = 20
        data = torch.rand(n_repetitions, 3, requires_grad=True)
        matrices = axis_angle_to_matrix(data)
        mdata = matrix_to_axis_angle(matrices)
        quats = axis_angle_to_quaternion(data)
        mdata2 = quaternion_to_axis_angle(quats)
        (grad,) = torch.autograd.grad(mdata.sum() + mdata2.sum(), data)
        self.assertTrue(torch.isfinite(grad).all())

    def test_to_axis_angle(self):
        """mtx -> axis_angle -> mtx"""
        data = random_rotations(13, dtype=torch.float64)
        euler_angles = matrix_to_axis_angle(data)
        euler_angles_fast = matrix_to_axis_angle(data)
        self.assertClose(data, axis_angle_to_matrix(euler_angles))
        self.assertClose(data, axis_angle_to_matrix(euler_angles_fast))
        self.assertClose(data, axis_angle_to_matrix(euler_angles, fast=True))

    def test_axis_angle_by_pi(self):
        """Rotations by exactly pi are recovered, and don't depend on the batch."""
        options = [0.0, -1.0, 1.0]
        axes = torch.nn.functional.normalize(
            torch.stack(
                [
                    torch.tensor(vec, dtype=torch.float64)
                    for vec in itertools.islice(  # exclude [0, 0, 0]
                        itertools.product(options, options, options), 1, None
                    )
                ]
            ),
            dim=-1,
        )
        # Rotation by pi around unit vector x is given by 2 x x^T - Id.
        R = 2 * torch.matmul(axes[..., None], axes[..., None, :]) - torch.eye(
            3, dtype=torch.float64
        )
        for fast in [False, True]:
            axis_angles = matrix_to_axis_angle(R, fast=fast)
            self.assertClose(
                axis_angles.norm(dim=-1),
                torch.full(axes.shape[:1], math.pi, dtype=torch.float64),
            )
            self.assertClose(axis_angle_to_matrix(axis_angles), R)
            # The axis of one rotation cannot depend on the others.
            singly = torch.stack(
                [matrix_to_axis_angle(r, fast=fast) for r in R.unbind()]
            )
            self.assertClose(singly, axis_angles)

    def test_axis_angle_near_pi(self):
        """The fast path stays accurate as the angle approaches pi."""
        for dtype, atol in [(torch.float64, 1e-9), (torch.float32, 1e-4)]:
            axes = torch.nn.functional.normalize(
                torch.randn(50, 3, dtype=dtype), dim=-1
            )
            for angle in [
                math.pi,
                math.pi - 1e-7,
                math.pi - 1e-5,
                math.pi - 1e-3,
                math.pi - 1e-2,
                math.pi - 0.1,
                2.0,
            ]:
                data = axes * angle
                R = axis_angle_to_matrix(data)
                axis_angles = matrix_to_axis_angle(R, fast=True)
                self.assertClose(axis_angle_to_matrix(axis_angles), R, atol=atol)
                self.assertClose(
                    axis_angles.norm(dim=-1),
                    torch.full(axes.shape[:1], angle, dtype=dtype),
                    atol=atol,
                )
                if angle < math.pi - 1e-2:
                    # Closer to pi than this, the sign of the axis is not
                    # determined to float32 precision (and both signs describe
                    # the same rotation to within the tolerance above).
                    self.assertClose(axis_angles, data, atol=atol)

    def test_axis_angle_to_matrix_fast(self):
        """The Rodrigues implementation agrees with the quaternion one."""
        data = torch.randn(100, 3, dtype=torch.float64)
        normalized = torch.nn.functional.normalize(data, dim=-1)
        data[:5] = 0.0
        data[5:10] = normalized[5:10] * math.pi
        data[10:15] = normalized[10:15] * 1e-12
        self.assertClose(
            axis_angle_to_matrix(data, fast=True),
            axis_angle_to_matrix(data),
            atol=1e-14,
        )

        # A zero angle is not a special case, but must still have gradients.
        zeros = torch.zeros(1, 3, dtype=torch.float64, requires_grad=True)
        matrices = axis_angle_to_matrix(zeros, fast=True)
        self.assertClose(matrices, torch.eye(3, dtype=torch.float64)[None])
        (grad,) = torch.autograd.grad(matrices.sum(), zeros)
        self.assertTrue(torch.isfinite(grad).all())

    def test_axis_angle_tiny(self):
        """Tiny angles are preserved, not flattened to zero, and have grads."""
        axis = torch.nn.functional.normalize(
            torch.tensor([[0.3, -0.5, 0.81]], dtype=torch.float64), dim=-1
        )
        for angle in [1e-3, 1e-8, 1e-9, 1e-12]:
            data = axis * angle
            R = axis_angle_to_matrix(data)
            for fast in [False, True]:
                # atol must be 0 here: the default would accept zero.
                self.assertClose(matrix_to_axis_angle(R, fast=fast), data, atol=0)

        identity = torch.eye(3, dtype=torch.float64)
        for fast in [False, True]:
            R = identity.clone().requires_grad_(True)
            axis_angles = matrix_to_axis_angle(R, fast=fast)
            self.assertClose(axis_angles, torch.zeros(3, dtype=torch.float64))
            (grad,) = torch.autograd.grad(axis_angles.sum(), R)
            self.assertTrue(torch.isfinite(grad).all())

    def test_quaternion_to_axis_angle_negative_real_part(self):
        """Nonzero multiples of q, such as -q, give the same axis angle vector."""
        axis = torch.tensor([0.36, 0.48, 0.8], dtype=torch.float64)
        angles = torch.tensor([1e-6, 1e-5, 1e-3, 0.1, 2.0, 3.0], dtype=torch.float64)
        expected = angles[:, None] * axis
        quaternions = axis_angle_to_quaternion(expected)
        for scale in [1, -1, 0.01, -100]:
            axis_angles = quaternion_to_axis_angle(scale * quaternions.float())
            self.assertClose(axis_angles.double(), expected, atol=0, rtol=1e-6)
        self.assertClose(
            quaternion_to_axis_angle(torch.tensor([-1.0, 0.0, 0.0, 0.0])),
            torch.zeros(3),
        )
        tiny = torch.tensor([1e-100, 1e-100, 0.0, 0.0], dtype=torch.float64)
        self.assertClose(
            quaternion_to_axis_angle(tiny),
            torch.tensor([math.pi / 2, 0.0, 0.0], dtype=torch.float64),
        )

    def test_quaternion_to_axis_angle_zero(self):
        """A zero quaternion, e.g. padding, gives zero with finite gradients."""
        for dtype in [torch.float16, torch.bfloat16, torch.float32, torch.float64]:
            quaternions = torch.tensor(
                [[0.0, 0.0, 0.0, 0.0], [0.9, 0.1, 0.2, 0.3]],
                dtype=dtype,
                requires_grad=True,
            )
            axis_angles = quaternion_to_axis_angle(quaternions)
            self.assertClose(axis_angles[0], torch.zeros(3, dtype=dtype))
            axis_angles.sum().backward()
            self.assertTrue(torch.isfinite(quaternions.grad).all())

    def test_quaternion_to_axis_angle_gradcheck(self):
        quaternions = torch.tensor(
            [
                [0.9, 0.1, -0.2, 0.3],
                [-0.9, 0.1, -0.2, 0.3],
                [2.0, -1.0, 0.5, 0.2],
                [-0.03, 0.01, 0.02, -0.01],
                [2.0, 0.0, 0.0, 0.0],
                [-0.5, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float64,
            requires_grad=True,
        )
        self.assertTrue(
            torch.autograd.gradcheck(quaternion_to_axis_angle, (quaternions,))
        )

    def test_axis_angle_batch_independence(self):
        """Every matrix in a batch is converted independently of the others."""
        angles = torch.tensor(
            [math.pi, math.pi, math.pi - 1e-9, math.pi - 1e-3, 3.0, 1.0, 0.5, 0.0],
            dtype=torch.float64,
        )
        axes = torch.nn.functional.normalize(
            torch.randn(angles.shape[0], 3, dtype=torch.float64), dim=-1
        )
        R = axis_angle_to_matrix(axes * angles[:, None])
        for fast in [False, True]:
            batched = matrix_to_axis_angle(R, fast=fast)
            singly = torch.stack(
                [matrix_to_axis_angle(r, fast=fast) for r in R.unbind()]
            )
            self.assertClose(batched, singly)

    def test_axis_angle_shapes(self):
        """Arbitrary leading dimensions, including none and zero."""
        R = random_rotations(24, dtype=torch.float64).reshape(2, 3, 4, 3, 3)
        # A rotation by pi, so that the near-pi branch is used too.
        axis = torch.tensor([0.0, 0.6, -0.8], dtype=torch.float64)
        R[1, 2, 0] = 2 * torch.outer(axis, axis) - torch.eye(3, dtype=torch.float64)
        for fast in [False, True]:
            axis_angles = matrix_to_axis_angle(R, fast=fast)
            self.assertEqual(axis_angles.shape, (2, 3, 4, 3))
            self.assertClose(axis_angle_to_matrix(axis_angles), R)

            self.assertEqual(matrix_to_axis_angle(R[0, 0, 0], fast=fast).shape, (3,))
            empty = torch.zeros(0, 3, 3, dtype=torch.float64)
            self.assertEqual(matrix_to_axis_angle(empty, fast=fast).shape, (0, 3))

    def test_axis_angle_near_pi_grad(self):
        """Round tripping is the identity, so its derivative is too."""
        axis = torch.nn.functional.normalize(
            torch.tensor([0.3, -0.5, 0.81], dtype=torch.float64), dim=-1
        )
        eye = torch.eye(3, dtype=torch.float64)
        for angle in [0.5, 2.0, math.pi - 0.02, math.pi - 1e-4]:
            data = axis * angle
            for fast in [False, True]:
                jacobian = torch.autograd.functional.jacobian(
                    lambda x, fast=fast: matrix_to_axis_angle(
                        axis_angle_to_matrix(x), fast=fast
                    ),
                    data,
                )
                self.assertClose(jacobian, eye, atol=1e-8)

        # At exactly pi the axis, and so the derivative, is ambiguous, but the
        # result must still be usable.
        R = (2 * torch.outer(axis, axis) - eye).requires_grad_(True)
        for fast in [False, True]:
            (grad,) = torch.autograd.grad(
                matrix_to_axis_angle(R, fast=fast).sum(), R, retain_graph=True
            )
            self.assertTrue(torch.isfinite(grad).all())

    def test_quaternion_application(self):
        """Applying a quaternion is the same as applying the matrix."""
        quaternions = random_quaternions(3, torch.float64)
        quaternions.requires_grad = True
        matrices = quaternion_to_matrix(quaternions)
        points = torch.randn(3, 3, dtype=torch.float64, requires_grad=True)
        transform1 = quaternion_apply(quaternions, points)
        transform2 = torch.matmul(matrices, points[..., None])[..., 0]
        self.assertClose(transform1, transform2)

        [p, q] = torch.autograd.grad(transform1.sum(), [points, quaternions])
        self.assertTrue(torch.isfinite(p).all())
        self.assertTrue(torch.isfinite(q).all())

    @staticmethod
    def _quaternion_apply_by_products(quaternions, points):
        """q p q*, computed with quaternion products."""
        points_as_quaternions = torch.nn.functional.pad(points, (1, 0))
        product = quaternion_raw_multiply(
            quaternion_raw_multiply(quaternions, points_as_quaternions),
            quaternion_invert(quaternions),
        )
        return product[..., 1:]

    def test_quaternion_application_broadcast_and_grad(self):
        """Values and gradients match quaternion products, for any quaternion."""
        shapes = [
            ((4,), (5, 3)),
            ((2, 1, 4), (3, 3)),
            ((2, 5, 4), (2, 5, 3)),
        ]
        for q_shape, p_shape in shapes:
            with self.subTest(q_shape=q_shape, p_shape=p_shape):
                quaternions = torch.randn(q_shape, dtype=torch.float64)
                quaternions.requires_grad_(True)
                points = torch.randn(p_shape, dtype=torch.float64, requires_grad=True)

                out = quaternion_apply(quaternions, points)
                expected = self._quaternion_apply_by_products(quaternions, points)
                self.assertEqual(out.shape, expected.shape)
                self.assertClose(out, expected)

                weights = torch.randn_like(out)
                grads = torch.autograd.grad(
                    (out * weights).sum(), [quaternions, points]
                )
                expected_grads = torch.autograd.grad(
                    (expected * weights).sum(), [quaternions, points]
                )
                self.assertClose(grads[0], expected_grads[0])
                self.assertClose(grads[1], expected_grads[1])

        identity = torch.tensor([1.0, 0.0, 0.0, 0.0])
        points = torch.randn(4, 3)
        self.assertClose(quaternion_apply(identity, points), points)

    def test_quaternion_application_invalid_shapes(self):
        with self.assertRaises(ValueError):
            quaternion_apply(torch.randn(5, 4), torch.randn(5, 2))
        with self.assertRaises(ValueError):
            quaternion_apply(torch.randn(5, 2), torch.randn(5, 3))

    def test_quaternion_invert(self):
        quaternions = random_quaternions(7, torch.float64)
        identity = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
        product = quaternion_raw_multiply(quaternions, quaternion_invert(quaternions))
        self.assertClose(product, identity.expand(7, 4))

    @unittest.skipIf(not torch.cuda.is_available(), "needs CUDA")
    def test_no_host_device_sync(self):
        """These functions do not wait for the GPU, e.g. by copying from the host."""
        quaternions = random_quaternions(7, device="cuda")
        matrices = quaternion_to_matrix(quaternions)
        points = torch.randn(7, 3, device="cuda")
        torch.cuda.set_sync_debug_mode("error")
        try:
            matrix_to_quaternion(matrices)
            quaternion_apply(quaternions, points)
            quaternion_invert(quaternions)
        finally:
            torch.cuda.set_sync_debug_mode("default")

    def test_6d(self):
        """Converting to 6d and back"""
        r = random_rotations(13, dtype=torch.float64)

        # 6D representation is not unique,
        # but we implement it by taking the first two rows of the matrix
        r6d = matrix_to_rotation_6d(r)
        self.assertClose(r6d, r[:, :2, :].reshape(-1, 6))

        # going to 6D and back should not change the matrix
        r_hat = rotation_6d_to_matrix(r6d)
        self.assertClose(r_hat, r)

        # moving the second row R2 in the span of (R1, R2) should not matter
        r6d[:, 3:] += 2 * r6d[:, :3]
        r6d[:, :3] *= 3.0
        r_hat = rotation_6d_to_matrix(r6d)
        self.assertClose(r_hat, r)

        # check that we map anything to a valid rotation
        r6d = torch.rand(13, 6)
        r6d[:4, :] *= 3.0
        r6d[4:8, :] -= 0.5
        r = rotation_6d_to_matrix(r6d)
        self.assertClose(
            torch.matmul(r, r.permute(0, 2, 1)), torch.eye(3).expand_as(r), atol=1e-6
        )

    @unittest.skipIf(
        not hasattr(getattr(torch, "jit", None), "script"),
        "torch.jit.script is not available",
    )
    def test_scriptable(self):
        torch.jit.script(axis_angle_to_matrix)
        torch.jit.script(axis_angle_to_quaternion)
        torch.jit.script(euler_angles_to_matrix)
        torch.jit.script(matrix_to_axis_angle)
        torch.jit.script(matrix_to_euler_angles)
        torch.jit.script(matrix_to_quaternion)
        torch.jit.script(matrix_to_rotation_6d)
        torch.jit.script(quaternion_apply)
        torch.jit.script(quaternion_multiply)
        torch.jit.script(quaternion_to_matrix)
        torch.jit.script(quaternion_to_axis_angle)
        torch.jit.script(random_quaternions)
        torch.jit.script(random_rotation)
        torch.jit.script(random_rotations)
        torch.jit.script(random_quaternions)
        torch.jit.script(rotation_6d_to_matrix)

    def _assert_quaternions_close(
        self,
        input: Union[torch.Tensor, np.ndarray],
        other: Union[torch.Tensor, np.ndarray],
        *,
        rtol: float = 1e-05,
        atol: float = 1e-08,
        equal_nan: bool = False,
        msg: Optional[str] = None,
    ):
        self.assertEqual(np.shape(input), np.shape(other))
        dot = (input * other).sum(-1)
        ones = torch.ones_like(dot)
        self.assertClose(
            dot.abs(), ones, rtol=rtol, atol=atol, equal_nan=equal_nan, msg=msg
        )
