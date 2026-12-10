import unittest

import numpy as np
import sympy
import torch

from efficient_kan import KANLinear
from kan import KAN
from src.rotation import paired_data
from src.mlp import SimpleMLP


class RegressionTests(unittest.TestCase):
    def setUp(self):
        self.previous_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        self.addCleanup(torch.set_default_dtype, self.previous_dtype)
        torch.manual_seed(10)

    def test_regrid_preserves_edge_scale(self):
        layer = KANLinear(1, 2)
        x = torch.linspace(-1, 1, 81)[:, None]
        with torch.no_grad():
            layer.spline_scaler.copy_(torch.tensor([[0.], [-3.]]))
            layer.spline_weight.fill_(1.)
        expected = layer(x)
        layer.update_grid(x)
        torch.testing.assert_close(layer(x), expected)

    def test_empty_spline_entropy_has_finite_gradient(self):
        layer = KANLinear(2, 1)
        with torch.no_grad():
            layer.spline_weight.zero_()
        loss = layer.regularization_loss()
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        self.assertTrue(layer.spline_weight.grad.isfinite().all())

    def test_symbolic_product_groups_match_forward(self):
        widths = [1, [0, 2]]
        model = KAN(width=widths, mult_arity=[[], [3, 2]], auto_save=False)
        self.assertEqual(widths[0], 1)
        for j in range(5):
            model.fix_symbolic(0, 0, j, "x", fit_params_bool=False)
            with torch.no_grad():
                model.symbolic_fun[0].affine[j, 0, 3] = j
        x = torch.tensor([[0.25], [0.5]])
        formula, variables = model.symbolic_formula()
        expected = np.stack(sympy.lambdify(variables, formula, "numpy")(x[:, 0].numpy()), axis=1)
        np.testing.assert_allclose(model(x).detach().numpy(), expected)

    def test_holdouts_are_paired_and_radially_disjoint(self):
        original, rotated = (paired_data(1, flag) for flag in (False, True))
        for (x, y), (xr, yr) in zip(original, rotated):
            torch.testing.assert_close(y, yr)
            torch.testing.assert_close(x.norm(dim=1), xr.norm(dim=1))
        self.assertLessEqual(original[1][0].norm(dim=1).max(), 1)
        self.assertGreater(original[2][0].norm(dim=1).min(), 1)

    def test_fit_metrics_at_final_weights(self):
        x = torch.rand(12, 2)
        data = dict(train_input=x, train_label=x[:, :1], test_input=x[:4], test_label=x[:4, :1])
        mlp = SimpleMLP(2, 3, 1)
        metrics = mlp.fit(data, steps=1)
        self.assertAlmostEqual(metrics["train_loss"][0], (mlp(x)-x[:, :1]).square().mean().item())
        model = KAN(width=[2, 1], auto_save=False)
        metrics = model.fit(data, opt="Adam", steps=1, batch=8, stop_grid_update_step=2)
        self.assertAlmostEqual(metrics["test_loss"][0]**2,
                               (model(x[:4])-x[:4, :1]).square().mean().item())


if __name__ == "__main__":
    unittest.main()
