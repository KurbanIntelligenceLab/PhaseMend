import unittest

import numpy as np

import radial_repair
import transfer_features as features




class TransferFeaturesTest(unittest.TestCase):
    def test_molecular_channels_match_existing_and_extend_to_sulfur_chlorine(self):
        data = dict(ptr=np.array([0, 5]), Z=np.array(radial_repair.ELEMENTS), n_atoms=np.array([5]),
                    retain=np.array([0]), R=np.random.default_rng(3).normal(size=(5, 3)))
        expected = radial_repair.features(data["ptr"], data["Z"], data["R"])
        np.testing.assert_array_equal(features.molecular_features(data), expected)
        data.update(ptr=np.array([0, 6]), Z=np.array([1, 6, 7, 8, 16, 17]), n_atoms=np.array([6]),
                    R=np.column_stack(([0, 10, 20, 30, 40, 41], np.zeros((6, 2)))))
        actual = features.molecular_features(data)
        self.assertEqual(actual.shape, (1, 672))
        expected = np.zeros((21, 32))
        expected[19] = np.exp(-((1 - radial_repair.CENTERS) / radial_repair.WIDTH) ** 2) * (1 + np.cos(np.pi/5)) / 12
        np.testing.assert_allclose(actual[0], expected.ravel(), rtol=1e-13)

    def test_no_unseen_element_channels(self):
        data = dict(ptr=np.array([0, 1, 2]), Z=np.array([1, 17]), n_atoms=np.array([1, 1]),
                    retain=np.array([0]), R=np.zeros((2, 3)))
        with self.assertRaisesRegex(ValueError, "retained species"):
            features.molecular_features(data)
