//! Define the interface for online mass-matrix estimators that update the transformation from samples collected during warmup.

use rand::Rng;

use crate::{
    Math, NutsError, SamplerStats,
    dynamics::{Point, TransformedPoint},
    nuts::{Collector, NutsOptions},
    transform::Transformation,
};

pub trait MassMatrixAdaptStrategy<M: Math>: SamplerStats<M> {
    type Transformation: Transformation<M>;
    type Collector: Collector<M, TransformedPoint<M>>;
    type Options: std::fmt::Debug + Default + Clone + Send + Sync + Copy;

    /// Add the draw in `collector` to the estimators of the current window.
    fn update_estimators(&mut self, math: &mut M, collector: &Self::Collector);

    /// Discard all draws, to start a new adaptation window.
    fn reset(&mut self, math: &mut M);

    fn current_count(&self) -> u64;

    /// Update the transformation from the draws of the current window and
    /// return if it was changed
    fn adapt(&self, math: &mut M, mass_matrix: &mut Self::Transformation) -> bool;

    fn new(math: &mut M, options: Self::Options, _num_tune: u64, _chain: u64) -> Self;

    /// Set the initial transformation. This does not add `point` to the
    /// estimators, which only see the draws of the adaptation windows.
    fn init<R: Rng + ?Sized>(
        &mut self,
        math: &mut M,
        _options: &mut NutsOptions,
        mass_matrix: &mut Self::Transformation,
        point: &impl Point<M>,
        _rng: &mut R,
    ) -> Result<(), NutsError>;

    fn new_collector(&self, math: &mut M) -> Self::Collector;
}
