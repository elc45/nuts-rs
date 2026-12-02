//! Orchestrate the tuning schedule that jointly adapts step size and mass matrix during warmup.

use std::{fmt::Debug, marker::PhantomData};

use nuts_derive::Storable;
use nuts_storable::{HasDims, Storable};
use rand::Rng;
use serde::{Deserialize, Serialize};

use super::stepsize::AcceptanceRateCollector;
use super::stepsize::{StepSizeSettings, Strategy as StepSizeStrategy};
use crate::dynamics::{
    DivergenceInfo, Hamiltonian, KineticEnergyKind, Point, State, TransformedHamiltonian,
    TransformedPoint,
};
use crate::transform::MassMatrixAdaptStrategy;
use crate::{
    NutsError,
    chain::AdaptStrategy,
    math::Math,
    nuts::{Collector, NutsOptions, StepInfo},
    sampler_stats::{SamplerStats, StatsDims},
    walnuts::WalnutsOptions,
    warmup::{DynamicsOptions, WarmupPhase, WarmupSchedule, set_phase_settings},
};

/// Stan's windowed warmup schedule.
///
/// Warmup starts with an initial buffer where only the step size is adapted,
/// followed by a series of adaptation windows, and ends with a terminal buffer
/// where only the step size is adapted. Each adaptation window is twice as
/// long as the one before. If the window after the next one would not fit
/// before the terminal buffer, the next window is extended to fill the
/// remaining draws. At the end of each window, the mass matrix is set from the
/// draws of that window, and the step size adaptation is restarted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StanWindows {
    pub(crate) init_buffer: u64,
    pub(crate) term_buffer: u64,
    /// The last draw of each adaptation window, in increasing order.
    pub(crate) window_ends: Vec<u64>,
}

impl StanWindows {
    pub(crate) fn new(num_tune: u64, init_buffer: u64, term_buffer: u64, base_window: u64) -> Self {
        assert!(base_window > 0);
        // Stan does not adapt the mass matrix with less than 20 warmup draws.
        if num_tune < 20 {
            return Self {
                init_buffer: 0,
                term_buffer: num_tune,
                window_ends: vec![],
            };
        }
        let (init_buffer, term_buffer, base_window) =
            if init_buffer + base_window + term_buffer > num_tune {
                let init = (0.15 * num_tune as f64) as u64;
                let term = (0.1 * num_tune as f64) as u64;
                (init, term, num_tune - (init + term))
            } else {
                (init_buffer, term_buffer, base_window)
            };

        let last_end = num_tune - term_buffer - 1;
        let mut window_size = base_window;
        let mut next_end = init_buffer + base_window - 1;
        let mut window_ends = vec![next_end];
        while next_end != last_end {
            window_size *= 2;
            next_end += window_size;
            if next_end != last_end && next_end + 2 * window_size >= num_tune - term_buffer {
                next_end = last_end;
            }
            window_ends.push(next_end);
        }

        Self {
            init_buffer,
            term_buffer,
            window_ends,
        }
    }

    /// Whether the draw is part of an adaptation window.
    fn in_window(&self, draw: u64) -> bool {
        self.window_ends
            .last()
            .is_some_and(|&last| draw >= self.init_buffer && draw <= last)
    }

    /// Whether the draw is the last draw of an adaptation window.
    fn is_window_end(&self, draw: u64) -> bool {
        self.window_ends.binary_search(&draw).is_ok()
    }
}

pub struct GlobalStrategy<M: Math, A: MassMatrixAdaptStrategy<M>> {
    step_size: StepSizeStrategy,
    mass_matrix_adapt: A,
    options: EuclideanAdaptOptions<A::Options>,
    schedule: WarmupSchedule,
    windows: StanWindows,
    tuning: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(default)]
pub struct EuclideanAdaptOptions<S: Debug + Default> {
    pub step_size_settings: StepSizeSettings,
    pub mass_matrix_options: S,
    /// Number of draws at the start of warmup where only the step size is
    /// adapted. This is the early warmup phase. Stan's `init_buffer`.
    pub init_buffer: u64,
    /// Number of draws at the end of warmup where only the step size is
    /// adapted. Stan's `term_buffer`.
    pub term_buffer: u64,
    /// Length of the first mass matrix adaptation window. Stan's `window`.
    ///
    /// If `init_buffer + base_window + term_buffer` is larger than the number
    /// of tuning draws, the buffers are set to 15% and 10% of the tuning draws
    /// instead, with a single window in between.
    pub base_window: u64,
    /// Selects the kinetic-energy form and the corresponding integrator.
    ///
    /// - [`KineticEnergyKind::Euclidean`]: standard leapfrog (default for most settings).
    /// - [`KineticEnergyKind::ExactNormal`]: geodesic leapfrog exact for a standard-normal
    ///   potential.
    /// - [`KineticEnergyKind::Microcanonical`]: isokinetic ESH-dynamics leapfrog (microcanonical
    ///   HMC); momentum is constrained to the unit sphere.
    ///
    /// MCLMC uses its own `trajectory_kind`, and requires the default here.
    pub trajectory_kind: KineticEnergyKind,
    /// If set, used instead of `trajectory_kind` in the early warmup phase
    /// (see [`WarmupPhase::Early`]). For instance, ExactNormal dynamics
    /// assume that the transformed posterior is close to a standard normal,
    /// which is not the case before the first mass matrix updates. Not
    /// supported with MCLMC.
    pub early_trajectory_kind: Option<KineticEnergyKind>,
    /// Soft clipping for gradients. None by default.
    pub gradient_clipping: Option<f64>,
    /// If set, used instead of `gradient_clipping` in the early warmup phase.
    /// Far from the typical set, gradients can be huge, and clipping keeps
    /// the first steps from shooting off. `1e6` by default.
    pub early_gradient_clipping: Option<f64>,
    /// Use WALNUTS (within-orbit adaptive step sizes) instead of plain NUTS.
    ///
    /// Each leapfrog step of the NUTS trajectory is split into smaller steps if
    /// needed to keep the energy error below `max_energy_error`. The step size
    /// is then adapted to the energy error of the unsplit steps. Not supported
    /// with [`KineticEnergyKind::Microcanonical`] or MCLMC.
    pub walnuts: Option<WalnutsOptions>,
}

impl<S: Debug + Default> EuclideanAdaptOptions<S> {
    pub(crate) fn validate(&self) -> anyhow::Result<()> {
        self.step_size_settings.validate()?;
        if self.base_window == 0 {
            anyhow::bail!("base_window must be at least 1");
        }
        self.validate_dynamics()?;
        Ok(())
    }
}

impl<S: Debug + Default> Default for EuclideanAdaptOptions<S> {
    fn default() -> Self {
        Self {
            step_size_settings: StepSizeSettings::default(),
            mass_matrix_options: S::default(),
            init_buffer: 75,
            term_buffer: 50,
            base_window: 25,
            trajectory_kind: KineticEnergyKind::default(),
            early_trajectory_kind: None,
            gradient_clipping: None,
            early_gradient_clipping: Some(1e6),
            walnuts: None,
        }
    }
}

impl<S: Debug + Default> DynamicsOptions for EuclideanAdaptOptions<S> {
    fn trajectory_kind(&self) -> KineticEnergyKind {
        self.trajectory_kind
    }

    fn early_trajectory_kind(&self) -> Option<KineticEnergyKind> {
        self.early_trajectory_kind
    }

    fn gradient_clipping(&self) -> Option<f64> {
        self.gradient_clipping
    }

    fn early_gradient_clipping(&self) -> Option<f64> {
        self.early_gradient_clipping
    }

    fn walnuts(&self) -> Option<WalnutsOptions> {
        self.walnuts
    }
}

impl<M: Math, A: MassMatrixAdaptStrategy<M>> GlobalStrategy<M, A> {
    /// Adaptation of a tuning draw, following Stan's windowed schedule.
    #[allow(clippy::too_many_arguments)]
    fn adapt_tuning<R: Rng + ?Sized>(
        &mut self,
        math: &mut M,
        options: &mut NutsOptions,
        hamiltonian: &mut TransformedHamiltonian<M, A::Transformation>,
        draw: u64,
        collector: &<Self as AdaptStrategy<M>>::Collector,
        state: &State<M, TransformedPoint<M>>,
        rng: &mut R,
    ) -> Result<(), NutsError> {
        if self.schedule.phase(draw) != WarmupPhase::FinalStepSize {
            self.step_size
                .update_min_micro_steps(self.options.walnuts.as_ref(), options);
        }
        self.step_size.update_estimator_early();

        if self.windows.in_window(draw) {
            self.mass_matrix_adapt
                .update_estimators(math, &collector.collector2);
        }

        let is_last = self.schedule.is_last_tuning_draw(draw);
        if self.windows.is_window_end(draw) {
            self.mass_matrix_adapt
                .adapt(math, hamiltonian.transformation_mut());
            self.mass_matrix_adapt.reset(math);
            let position = math.box_array(state.point().position());
            self.step_size
                .restart(math, options, hamiltonian, &position, rng)?;
        }
        self.step_size.update_stepsize(rng, hamiltonian, is_last);
        Ok(())
    }
}

impl<M: Math, A: MassMatrixAdaptStrategy<M>> AdaptStrategy<M> for GlobalStrategy<M, A> {
    type Hamiltonian = TransformedHamiltonian<M, A::Transformation>;
    type Collector =
        CombinedCollector<M, TransformedPoint<M>, AcceptanceRateCollector, A::Collector>;
    type Options = EuclideanAdaptOptions<A::Options>;

    fn new(math: &mut M, options: Self::Options, num_tune: u64, chain: u64) -> Self {
        let windows = StanWindows::new(
            num_tune,
            options.init_buffer,
            options.term_buffer,
            options.base_window,
        );

        Self {
            step_size: StepSizeStrategy::new(options.step_size_settings, options.walnuts.is_none()),
            mass_matrix_adapt: A::new(math, options.mass_matrix_options, num_tune, chain),
            options,
            schedule: WarmupSchedule {
                early_end: windows.init_buffer,
                final_start: num_tune - windows.term_buffer,
                num_tune,
            },
            windows,
            tuning: true,
        }
    }

    fn init<R: Rng + ?Sized>(
        &mut self,
        math: &mut M,
        options: &mut NutsOptions,
        hamiltonian: &mut Self::Hamiltonian,
        position: &[f64],
        rng: &mut R,
    ) -> Result<(), NutsError> {
        // The initial step size search should already use the settings of
        // the first draw.
        set_phase_settings(self.schedule.phase(0), &self.options, options, hamiltonian);
        let state = hamiltonian.init_state_untransformed(math, position)?;
        self.mass_matrix_adapt.init(
            math,
            options,
            hamiltonian.transformation_mut(),
            state.point(),
            rng,
        )?;
        self.step_size
            .init(math, options, hamiltonian, position, rng)?;
        Ok(())
    }

    fn adapt<R: Rng + ?Sized>(
        &mut self,
        math: &mut M,
        options: &mut NutsOptions,
        hamiltonian: &mut Self::Hamiltonian,
        draw: u64,
        collector: &Self::Collector,
        state: &State<M, TransformedPoint<M>>,
        rng: &mut R,
    ) -> Result<(), NutsError> {
        self.step_size.update(&collector.collector1);

        match self.schedule.phase(draw) {
            WarmupPhase::Early | WarmupPhase::Main | WarmupPhase::FinalStepSize => {
                self.adapt_tuning(math, options, hamiltonian, draw, collector, state, rng)?;
            }
            WarmupPhase::Sampling => {
                // Needed for step size jitter
                self.step_size.update_stepsize(rng, hamiltonian, true);
                self.tuning = false;
            }
        }
        if self.schedule.is_phase_end(draw) {
            set_phase_settings(
                self.schedule.phase(draw + 1),
                &self.options,
                options,
                hamiltonian,
            );
        }
        Ok(())
    }

    fn new_collector(&self, math: &mut M) -> Self::Collector {
        Self::Collector::new(
            self.step_size.new_collector(),
            self.mass_matrix_adapt.new_collector(math),
        )
    }

    fn is_tuning(&self) -> bool {
        self.tuning
    }

    fn phase(&self, draw: u64) -> WarmupPhase {
        self.schedule.phase(draw)
    }

    fn last_num_steps(&self) -> u64 {
        self.step_size.last_n_steps
    }

    fn last_num_gradients(&self) -> u64 {
        self.step_size.last_n_gradients
    }
}

#[derive(Debug, Storable)]
pub struct GlobalStrategyStats<P: HasDims, S: Storable<P>, M: Storable<P>> {
    #[storable(flatten)]
    pub step_size: S,
    #[storable(flatten)]
    pub mass_matrix: M,
    pub tuning: bool,
    #[storable(ignore)]
    _phantom: std::marker::PhantomData<fn() -> P>,
}

#[derive(Debug)]
pub struct GlobalStrategyStatsOptions<M: Math, A: MassMatrixAdaptStrategy<M>> {
    pub step_size: (),
    pub mass_matrix: A::StatsOptions,
}

impl<M: Math, A: MassMatrixAdaptStrategy<M>> Clone for GlobalStrategyStatsOptions<M, A> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<M: Math, A: MassMatrixAdaptStrategy<M>> Copy for GlobalStrategyStatsOptions<M, A> {}

impl<M: Math, A> SamplerStats<M> for GlobalStrategy<M, A>
where
    A: MassMatrixAdaptStrategy<M>,
{
    type Stats =
        GlobalStrategyStats<StatsDims, <StepSizeStrategy as SamplerStats<M>>::Stats, A::Stats>;
    type StatsOptions = GlobalStrategyStatsOptions<M, A>;

    fn extract_stats(&self, math: &mut M, opt: Self::StatsOptions) -> Self::Stats {
        GlobalStrategyStats {
            step_size: {
                let _: () = opt.step_size;
                self.step_size.extract_stats(math, ())
            },
            mass_matrix: self.mass_matrix_adapt.extract_stats(math, opt.mass_matrix),
            tuning: self.tuning,
            _phantom: PhantomData,
        }
    }
}

pub struct CombinedCollector<M, P, C1, C2>
where
    M: Math,
    P: Point<M>,
    C1: Collector<M, P>,
    C2: Collector<M, P>,
{
    pub collector1: C1,
    pub collector2: C2,
    _phantom: PhantomData<M>,
    _phantom2: PhantomData<P>,
}

impl<M, P, C1, C2> CombinedCollector<M, P, C1, C2>
where
    M: Math,
    P: Point<M>,
    C1: Collector<M, P>,
    C2: Collector<M, P>,
{
    pub fn new(collector1: C1, collector2: C2) -> Self {
        CombinedCollector {
            collector1,
            collector2,
            _phantom: PhantomData,
            _phantom2: PhantomData,
        }
    }
}

impl<M, P, C1, C2> Collector<M, P> for CombinedCollector<M, P, C1, C2>
where
    M: Math,
    P: Point<M>,
    C1: Collector<M, P>,
    C2: Collector<M, P>,
{
    fn register_leapfrog(
        &mut self,
        math: &mut M,
        start: &State<M, P>,
        end: &State<M, P>,
        divergence_info: Option<&DivergenceInfo>,
        step: &StepInfo,
    ) {
        self.collector1
            .register_leapfrog(math, start, end, divergence_info, step);
        self.collector2
            .register_leapfrog(math, start, end, divergence_info, step);
    }

    fn register_draw(&mut self, math: &mut M, state: &State<M, P>, info: &crate::nuts::SampleInfo) {
        self.collector1.register_draw(math, state, info);
        self.collector2.register_draw(math, state, info);
    }

    fn register_init(
        &mut self,
        math: &mut M,
        state: &State<M, P>,
        options: &crate::nuts::NutsOptions,
    ) {
        self.collector1.register_init(math, state, options);
        self.collector2.register_init(math, state, options);
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::math::test_logps::NormalLogp;
    use crate::{
        Chain, DiagAdaptExpSettings,
        chain::{NutsChain, StatOptions},
        dynamics::{
            DivergenceStatsOptions, KineticEnergyKind, TransformedHamiltonian,
            TransformedPointStatsOptions,
        },
        math::CpuMath,
        transform::{DiagAdaptStrategy, DiagMassMatrix},
    };

    #[test]
    fn stan_windows() {
        let windows = |num_tune| StanWindows::new(num_tune, 75, 50, 25);

        let default = windows(1000);
        assert_eq!(default.init_buffer, 75);
        assert_eq!(default.term_buffer, 50);
        assert_eq!(default.window_ends, [99, 149, 249, 449, 949]);

        assert_eq!(windows(2000).window_ends, [99, 149, 249, 449, 849, 1949]);
        // The second window would not leave room for a third one.
        assert_eq!(windows(180).window_ends, [99, 129]);
        assert_eq!(windows(200).window_ends, [99, 149]);
        assert_eq!(windows(150).window_ends, [99]);

        // Too short for the configured buffers.
        assert_eq!(
            windows(100),
            StanWindows {
                init_buffer: 15,
                term_buffer: 10,
                window_ends: vec![89],
            }
        );

        // No mass matrix adaptation with less than 20 tuning draws.
        let short = windows(19);
        assert!(short.window_ends.is_empty());
        assert!((0..19).all(|draw| !short.in_window(draw)));

        assert!(!default.in_window(74));
        assert!(default.in_window(75));
        assert!(default.in_window(949));
        assert!(!default.in_window(950));
        assert!(default.is_window_end(249));
        assert!(!default.is_window_end(250));
    }

    #[test]
    fn instanciate_adaptive_sampler() {
        let ndim = 10;
        let func = NormalLogp::new(ndim, 30.);
        let mut math = CpuMath::new(func);
        let num_tune = 100;
        let options = EuclideanAdaptOptions::<DiagAdaptExpSettings>::default();
        let strategy =
            GlobalStrategy::<_, DiagAdaptStrategy<_>>::new(&mut math, options, num_tune, 0u64);

        let mass_matrix = DiagMassMatrix::new(&mut math, true);

        let hamiltonian: TransformedHamiltonian<_, DiagMassMatrix<CpuMath<NormalLogp>>> =
            TransformedHamiltonian::new(&mut math, mass_matrix, KineticEnergyKind::Euclidean, None);

        let options = NutsOptions {
            maxdepth: 10u64,
            mindepth: 0,
            check_turning: true,
            target_integration_time: None,
            extra_doublings: 0,
            max_energy_error: 1000.0,
            max_leapfrog_steps: None,
            walnuts: None,
        };

        let rng = {
            use rand::SeedableRng;
            rand::rngs::StdRng::seed_from_u64(42)
        };
        let chain = 0u64;

        let stats_options = StatOptions {
            adapt: GlobalStrategyStatsOptions {
                step_size: (),
                mass_matrix: (),
            },
            hamiltonian: -1i64,
            point: TransformedPointStatsOptions {
                store_gradient: true,
                store_unconstrained: true,
                store_transformed: false,
            },
            divergence: DivergenceStatsOptions {
                store_divergences: true,
            },
        };

        let mut sampler = NutsChain::new(
            math,
            hamiltonian,
            strategy,
            options,
            rng,
            chain,
            stats_options,
        );
        sampler.set_position(&vec![1.5f64; ndim]).unwrap();
        for _ in 0..200 {
            sampler.draw().unwrap();
        }

        // Check that we arrive at 3
        let (last_position, _, _, prog) = sampler.expanded_draw().unwrap();
        dbg!(&last_position);
        for p in last_position {
            assert!((p - 30.).abs() < 5.0);
        }
        assert!(!prog.diverging);
    }
}
