import unittest
import numpy as np
from yun_tong.exposure.classical import ExposureConfig, box_mean, guided_base, tone_curve, enhance


def slow_mean(x, radius):
    return np.array([[x[max(0,y-radius):y+radius+1, max(0,z-radius):z+radius+1].mean()
                      for z in range(x.shape[1])] for y in range(x.shape[0])])


class ClassicalExposureTests(unittest.TestCase):
    def test_box_mean_matches_direct_windows_at_edges_and_oversized_radius(self):
        x = np.random.default_rng(253).random((5, 7))
        for radius in [0, 1, 3, 20]:
            np.testing.assert_allclose(box_mean(x, radius), slow_mean(x, radius), atol=1e-13)

    def test_guided_filter_matches_independent_window_reference(self):
        x = np.random.default_rng(24).random((7, 9))
        m = slow_mean(x, 2)
        var = slow_mean(x*x, 2)-m*m
        a = var/(var+.001)
        b = m-a*m
        expected = slow_mean(a, 2)*x+slow_mean(b, 2)
        np.testing.assert_allclose(guided_base(x, 2, .001), expected, atol=1e-12)

    def test_curve_grid_monotone_bounded_and_preserves_endpoints(self):
        x = np.linspace(0, 1, 10001)
        for gamma in [.85, 1, 1.15]:
            for strength in [0, 1, 2]:
                y = tone_curve(x, gamma, strength)
                self.assertEqual((y[0], y[-1]), (0, 1))
                self.assertTrue(np.all(np.diff(y) >= -1e-12))
                self.assertTrue(np.all((y >= 0) & (y <= 1)))
        self.assertLess(tone_curve(.9, 1, 1), .9)
        self.assertAlmostEqual(float(tone_curve(.25, .85, 0)), .25**.85)

    def test_identity_and_near_black_preservation(self):
        image = np.random.default_rng(253).random((23, 17, 3), dtype=np.float32)
        image[0,0],image[0,1],image[0,2] = 0, 1, [1,0,0]
        image[0,3] = [1e-8,0,1e-8]
        before = image.copy()
        for method in ['global','local']:
            result = enhance(image, ExposureConfig(method=method, gamma=1, highlight_strength=0))
            np.testing.assert_allclose(result, image, atol=1e-7, rtol=0)
            np.testing.assert_array_equal(np.rint(result*255).astype('uint8'), np.rint(image*255).astype('uint8'))
            changed = enhance(image, ExposureConfig(method=method))
            np.testing.assert_array_equal(changed[0,3], image[0,3])
        np.testing.assert_array_equal(image,before)

    def test_parameter_grid_finite_shape_and_chromatic_clipping(self):
        image = np.random.default_rng(0).random((19, 21, 3), dtype=np.float32)
        image[0] = 0;image[-1] = 1
        for method in ['global','local']:
            for gamma in [.85,1,1.15]:
                for strength in [0,1,2]:
                    result = enhance(image, ExposureConfig(method=method,gamma=gamma,highlight_strength=strength))
                    self.assertEqual((result.shape,result.dtype),(image.shape,np.dtype('float32')))
                    self.assertTrue(np.isfinite(result).all())
                    self.assertTrue(np.all((result>=0)&(result<=1)))
        for v in [0,.25,.9,1]:
            flat = np.full((7,9,3),v,dtype=np.float32)
            np.testing.assert_allclose(enhance(flat,ExposureConfig(method='global')),
                                       enhance(flat,ExposureConfig(method='local')),atol=1e-7)
        self.assertGreater(np.max(np.abs(enhance(image,ExposureConfig(method='global'))-
                                          enhance(image,ExposureConfig(method='local')))), 1e-5)

    def test_invalid_inputs_and_parameters_are_rejected(self):
        for image in [np.zeros((3,3,3),dtype=np.uint8),np.zeros((3,3),dtype=np.float32),
                      np.full((3,3,3),np.nan,dtype=np.float32),np.full((3,3,3),1.1,dtype=np.float32)]:
            with self.assertRaises(ValueError): enhance(image,ExposureConfig())
        for values in [dict(gamma=0),dict(gamma=float('nan')),dict(highlight_strength=3),
                       dict(highlight_knee=1),dict(guided_radius=True),dict(guided_regularization=0),dict(method='fake')]:
            with self.assertRaises(ValueError): ExposureConfig(**values)


if __name__ == '__main__':
    unittest.main()
