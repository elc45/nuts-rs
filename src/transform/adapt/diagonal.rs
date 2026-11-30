//! Online estimator that adapts the diagonal mass matrix from draw and gradient variance during warmup.

use std::marker::PhantomData;

use nuts_derive::Storable;
use rand::Rng;
use serde::{Deserialize, Serialize};

use crate::{
    Math, NutsError, SamplerStats,
    dynamics::{Point, State},
    nuts::{Collector, NutsOptions},
    transform::{DiagMassMatrix, adapt::strategy::MassMatrixAdaptStrategy},
};

#[derive(Debug)]
pub struct RunningVariance<M: Math> {
    mean: M::Vector,
    variance: M::Vector,
    count: u64,
}

impl<M: Math> RunningVariance<M> {
    pub(crate) fn new(math: &mut M) -> Self {
        Self {
            mean: math.new_array(),
            variance: math.new_array(),
            count: 0,
        }
    }

    pub(crate) fn add_sample(&mut self, math: &mut M, value: &M::Vector) {
        self.count += 1;
        if self.count == 1 {
            math.copy_into(value, &mut self.mean);
        } else {
            math.array_update_variance(
                &mut self.mean,
                &mut self.variance,
                value,
                (self.count as f64).recip(),
            );
        }
    }

    /// Return current variance and scaling factor
    pub(crate) fn current(&self) -> (&M::Vector, f64) {
        assert!(self.count > 1);
        (&self.variance, ((self.count - 1) as f64).recip())
    }

    pub(crate) fn count(&self) -> u64 {
        self.count
    }
}

pub struct DrawGradCollector<M: Math> {
    pub(crate) draw: M::Vector,
    pub(crate) grad: M::Vector,
    pub(crate) is_good: bool,
}

impl<M: Math> DrawGradCollector<M> {
    pub(crate) fn new(math: &mut M) -> Self {
        DrawGradCollector {
            draw: math.new_array(),
            grad: math.new_array(),
            is_good: true,
        }
    }
}

impl<M: Math, P: Point<M>> Collector<M, P> for DrawGradCollector<M> {
    fn register_draw(&mut self, math: &mut M, state: &State<M, P>, info: &crate::nuts::SampleInfo) {
        math.copy_into(state.point().position(), &mut self.draw);
        math.copy_into(state.point().gradient(), &mut self.grad);
        let idx = state.index_in_trajectory();
        if info.divergence_info.is_some() {
            self.is_good = idx.abs() > 4;
        } else {
            self.is_good = idx != 0;
        }
    }
}

const LOWER_LIMIT: f64 = 1e-20f64;
const UPPER_LIMIT: f64 = 1e20f64;

const INIT_LOWER_LIMIT: f64 = 1e-20f64;
const INIT_UPPER_LIMIT: f64 = 1e20f64;

/// Settings for mass matrix adaptation
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct DiagAdaptExpSettings {
    pub store_mass_matrix: bool,
    pub use_grad_based_estimate: bool,
    /// Estimate the mass matrix like Stan's `diag_e` metric: start from the
    /// identity, use the regularized sample variance of all draws, and ignore
    /// gradients. Takes precedence over `use_grad_based_estimate`.
    #[serde(default)]
    pub use_stan_estimate: bool,
}

impl Default for DiagAdaptExpSettings {
    fn default() -> Self {
        Self {
            store_mass_matrix: false,
            use_grad_based_estimate: true,
            use_stan_estimate: false,
        }
    }
}

/// Shrinkage towards `STAN_REG_TARGET` with weight `STAN_REG_WEIGHT / (n + STAN_REG_WEIGHT)`,
/// matching `stan::mcmc::diag_e_adapt`.
const STAN_REG_WEIGHT: f64 = 5.0;
const STAN_REG_TARGET: f64 = 1e-3;

pub struct Strategy<M: Math> {
    exp_variance_draw: RunningVariance<M>,
    exp_variance_grad: RunningVariance<M>,
    exp_variance_grad_bg: RunningVariance<M>,
    exp_variance_draw_bg: RunningVariance<M>,
    _settings: DiagAdaptExpSettings,
    _phantom: PhantomData<M>,
}

#[derive(Debug, Storable)]
pub struct Stats {}

impl<M: Math> SamplerStats<M> for Strategy<M> {
    type Stats = Stats;
    type StatsOptions = ();

    fn extract_stats(&self, _math: &mut M, _opt: Self::StatsOptions) -> Self::Stats {
        Stats {}
    }
}

impl<M: Math> MassMatrixAdaptStrategy<M> for Strategy<M> {
    type Transformation = DiagMassMatrix<M>;
    type Collector = DrawGradCollector<M>;
    type Options = DiagAdaptExpSettings;

    fn update_estimators(&mut self, math: &mut M, collector: &DrawGradCollector<M>) {
        if collector.is_good | self._settings.use_stan_estimate {
            self.exp_variance_draw.add_sample(math, &collector.draw);
            self.exp_variance_grad.add_sample(math, &collector.grad);
            self.exp_variance_draw_bg.add_sample(math, &collector.draw);
            self.exp_variance_grad_bg.add_sample(math, &collector.grad);
        }
    }

    fn switch(&mut self, math: &mut M) {
        self.exp_variance_draw =
            std::mem::replace(&mut self.exp_variance_draw_bg, RunningVariance::new(math));
        self.exp_variance_grad =
            std::mem::replace(&mut self.exp_variance_grad_bg, RunningVariance::new(math));
    }

    fn current_count(&self) -> u64 {
        assert!(self.exp_variance_draw.count() == self.exp_variance_grad.count());
        self.exp_variance_draw.count()
    }

    fn background_count(&self) -> u64 {
        assert!(self.exp_variance_draw_bg.count() == self.exp_variance_grad_bg.count());
        self.exp_variance_draw_bg.count()
    }

    /// Give the opportunity to update the potential and return if it was changed
    fn adapt(&self, math: &mut M, mass_matrix: &mut DiagMassMatrix<M>) -> bool {
        if self.current_count() < 3 {
            return false;
        }

        let (draw_var, draw_scale) = self.exp_variance_draw.current();
        let (grad_var, grad_scale) = self.exp_variance_grad.current();
        assert!(draw_scale == grad_scale);

        let draw_mean = &self.exp_variance_draw.mean;
        let grad_mean = &self.exp_variance_grad.mean;

        if self._settings.use_stan_estimate {
            let n = self.exp_variance_draw.count() as f64;
            let mut reg_var = math.new_array();
            math.fill_array(
                &mut reg_var,
                STAN_REG_TARGET * STAN_REG_WEIGHT / (n + STAN_REG_WEIGHT),
            );
            math.axpy(draw_var, &mut reg_var, draw_scale * n / (n + STAN_REG_WEIGHT));
            mass_matrix.update_diag_draw(
                math,
                draw_mean,
                &reg_var,
                1.0,
                None,
                (LOWER_LIMIT, UPPER_LIMIT),
            );
        } else if self._settings.use_grad_based_estimate {
            mass_matrix.update_diag_draw_grad(
                math,
                draw_mean,
                grad_mean,
                draw_var,
                grad_var,
                None,
                (LOWER_LIMIT, UPPER_LIMIT),
            );
        } else {
            let scale = (self.exp_variance_draw.count() as f64).recip();
            mass_matrix.update_diag_draw(
                math,
                draw_mean,
                draw_var,
                scale,
                None,
                (LOWER_LIMIT, UPPER_LIMIT),
            );
        }

        true
    }

    fn new(math: &mut M, options: Self::Options, _num_tune: u64, _chain: u64) -> Self {
        Self {
            exp_variance_draw: RunningVariance::new(math),
            exp_variance_grad: RunningVariance::new(math),
            exp_variance_draw_bg: RunningVariance::new(math),
            exp_variance_grad_bg: RunningVariance::new(math),
            _settings: options,
            _phantom: PhantomData,
        }
    }

    fn init<R: Rng + ?Sized>(
        &mut self,
        math: &mut M,
        _options: &mut NutsOptions,
        mass_matrix: &mut Self::Transformation,
        point: &impl Point<M>,
        _rng: &mut R,
    ) -> Result<(), NutsError> {
        if self._settings.use_stan_estimate {
            let mut ones = math.new_array();
            math.fill_array(&mut ones, 1.0);
            let mut zeros = math.new_array();
            math.fill_array(&mut zeros, 0.0);
            mass_matrix.set_transform(math, &ones, &zeros);
            return Ok(());
        }

        self.exp_variance_draw.add_sample(math, point.position());
        self.exp_variance_draw_bg.add_sample(math, point.position());
        self.exp_variance_grad.add_sample(math, point.gradient());
        self.exp_variance_grad_bg.add_sample(math, point.gradient());

        mass_matrix.update_diag_grad(
            math,
            point.position(),
            point.gradient(),
            1f64,
            (INIT_LOWER_LIMIT, INIT_UPPER_LIMIT),
        );

        Ok(())
    }

    fn new_collector(&self, math: &mut M) -> Self::Collector {
        DrawGradCollector::new(math)
    }
}

#[cfg(test)]
mod tests {
    use super::{DiagAdaptExpSettings, RunningVariance, Strategy};
    use crate::math::test_logps::NormalLogp;
    use crate::math::{CpuMath, Math};
    use crate::transform::{DiagMassMatrix, adapt::strategy::MassMatrixAdaptStrategy};

    #[test]
    fn running_variance_matches_sample_variance() {
        let draws = [
            [1.0, -3.0],
            [2.0, 0.5],
            [3.0, 10.0],
            [4.0, 2.0],
            [-6.0, 0.0],
        ];
        let mut math = CpuMath::new(NormalLogp::new(2, 0.0));
        let mut estimator = RunningVariance::new(&mut math);
        let mut value = math.new_array();
        for draw in &draws {
            math.read_from_slice(&mut value, draw);
            estimator.add_sample(&mut math, &value);
        }

        let (variance, scale) = estimator.current();
        let mut variance_out = [0.0; 2];
        math.write_to_slice(variance, &mut variance_out);
        let mut mean_out = [0.0; 2];
        math.write_to_slice(&estimator.mean, &mut mean_out);

        let n = draws.len() as f64;
        for i in 0..2 {
            let mean = draws.iter().map(|d| d[i]).sum::<f64>() / n;
            let expected = draws.iter().map(|d| (d[i] - mean).powi(2)).sum::<f64>() / (n - 1.0);
            approx::assert_relative_eq!(mean_out[i], mean, max_relative = 1e-12);
            approx::assert_relative_eq!(variance_out[i] * scale, expected, max_relative = 1e-12);
        }
    }

    #[test]
    fn stan_estimate_matches_regularized_sample_variance() {
        let draws = [
            [1.0, -3.0],
            [2.0, 0.5],
            [3.0, 10.0],
            [4.0, 2.0],
            [-6.0, 0.0],
        ];
        let mut math = CpuMath::new(NormalLogp::new(2, 0.0));
        let settings = DiagAdaptExpSettings {
            use_stan_estimate: true,
            ..Default::default()
        };
        let mut strategy = Strategy::new(&mut math, settings, 100, 0);
        let mut mass_matrix = DiagMassMatrix::new(&mut math, false);
        let mut collector = strategy.new_collector(&mut math);
        // Draws that the default estimator would discard must still count.
        collector.is_good = false;
        for draw in &draws {
            math.read_from_slice(&mut collector.draw, draw);
            math.fill_array(&mut collector.grad, f64::NAN);
            strategy.update_estimators(&mut math, &collector);
        }
        assert!(strategy.adapt(&mut math, &mut mass_matrix));

        let mut stds = [0.0; 2];
        math.write_to_slice(mass_matrix.stds(), &mut stds);
        let n = draws.len() as f64;
        for i in 0..2 {
            let mean = draws.iter().map(|d| d[i]).sum::<f64>() / n;
            let var = draws.iter().map(|d| (d[i] - mean).powi(2)).sum::<f64>() / (n - 1.0);
            let expected = (n / (n + 5.0)) * var + 1e-3 * (5.0 / (n + 5.0));
            approx::assert_relative_eq!(stds[i].powi(2), expected, max_relative = 1e-12);
        }
    }
}
