use rand::distr::weighted::WeightedIndex;
use rand::Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha20Rng;
use rand_distr::{Distribution, Exp, Normal};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs::read_to_string;
use std::path::Path;

/// System parameters that define the rates of birth, death and immigration.
///
/// Birth is defined as $\text{birth}(n) = a_1n - b_1n^2$.
///
/// Death is defined as $\text{death}(n) = a_2n + b_2n^2$
///
/// Thus a1 and a2 are the usual per-individual birth and death rates, and b1 and b2 are the
/// feedback effects to first order of increasing the population size.
/// a1 and a2 have units of 1 per second, and b1 and b2 have units of 1 per second-individual
///
/// I is the immigration rates, in individuals per second (or 1 per second, really).
///
/// The multiplicity is used as a weight vector for the litter size (how many individuals are
/// born in a single birth event). The first value is the weight for a single new individual,
/// the second for 2 new individuals, and so on. One could normalize these so they sum up to 1
/// but that's not necessary. The units are just \[1\].
#[allow(non_snake_case)]
#[derive(Serialize, Deserialize, Debug)]
pub struct Parameters {
    /// Per individual birth rate
    pub a1: f64,
    /// Per individual death rate
    pub a2: f64,
    /// Birth negative feedback coefficient
    pub b1: f64,
    /// Death feedback coefficient
    pub b2: f64,
    /// Immigration rate
    pub I: f64,
    /// Multiplicity weight vector
    pub multiplicity: Vec<f64>,
}

#[derive(Copy, Clone, Debug)]
enum Event {
    Death,
    Birth,
    Immigration,
}

impl Parameters {
    /// This function opens the file at the given path and creates parameters from the JSON
    /// string written in the file.
    /// We should provide a method to create such JSON files in a script for ease of use.
    pub fn from_json_file<P: AsRef<Path>>(path: P) -> Parameters {
        let s = read_to_string(path).expect("Path could not be opened");
        serde_json::from_str(s.as_str()).expect("JSON parsing error in {path}")
    }

    /// This function creates the parameters from a single slice of floats, in the usual order.
    /// This is used for CLI interface creation of Parameters in our application.
    pub fn from_vec(v: &[f64]) -> Parameters {
        Parameters {
            a1: v[0],
            a2: v[1],
            b1: v[2],
            b2: v[3],
            I: v[4],
            multiplicity: v[5..].to_vec(),
        }
    }

    /// alpha is the "low population" exponential time dependence of the system. When positive,
    /// the system grows exponentially with this rate, when negative decays exponentially with
    /// this rate. Since we may have feedback effects through b1 and b2, a growing population
    /// could reach an asymptotic stable size eventually.
    pub fn alpha<N: Into<f64> + Copy>(&self, n: N) -> f64 {
        self.barnu() * self.birth(n) - self.death(n)
    }

    /// The per-second birth rate at the current population size.
    pub fn birth<N: Into<f64>>(&self, n: N) -> f64 {
        self.a1 - self.b1 * n.into()
    }

    /// The per-second death rate at the current population size.
    pub fn death<N: Into<f64>>(&self, n: N) -> f64 {
        self.a2 + self.b2 * n.into()
    }

    /// The per-second total rate of any occurence at the current population size.
    pub fn rate<N: Into<f64> + Copy>(&self, n: N) -> f64 {
        self.I + n.into() * (self.birth(n) + self.death(n))
    }

    /// The average litter size for this system. This can and should be computed once for every
    /// system and then reused.
    pub fn barnu(&self) -> f64 {
        let total: f64 = self.multiplicity.iter().sum::<f64>();
        self.multiplicity
            .iter()
            .zip(1..self.multiplicity.len() + 1)
            .map(|(x, y)| x * (y as f64))
            .sum::<f64>()
            / total
    }

    /// The second moment (mean x^2 value) of the multiplicity vector. This can and should be
    /// computed once for every system and then reused.
    pub fn barnu2(&self) -> f64 {
        let total: f64 = self.multiplicity.iter().sum::<f64>();
        let range2 = (1..self.multiplicity.len() + 1).map(|x| x * x);
        self.multiplicity
            .iter()
            .zip(range2)
            .map(|(x, y)| x * (y as f64))
            .sum::<f64>()
            / total
    }

    fn sample_child<R: Rng>(&self, rng: &mut R) -> u32 {
        let wi = WeightedIndex::new(&*self.multiplicity).unwrap();
        (wi.sample(rng) + 1) as u32
    }

    fn sample<R: Rng, N: Into<f64> + Copy>(&self, n: N, rng: &mut R) -> i32 {
        let wi = WeightedIndex::new([self.I, n.into() * self.death(n), n.into() * self.birth(n)])
            .unwrap();
        let events = [Event::Immigration, Event::Death, Event::Birth];
        let event = events[wi.sample(rng)];
        match event {
            Event::Death => -1_i32,
            Event::Immigration => 1_i32,
            Event::Birth => self.sample_child(rng) as i32,
        }
    }
}

impl fmt::Display for Parameters {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "Parameters(a1: {}, a2: {}, b1: {}, b2: {}, I: {})",
            self.a1, self.a2, self.b1, self.b2, self.I
        )
    }
}

/// Sample an SDE model with forward Euler numeric scheme for a given system to a given time.
///
/// # Arguments
///
/// * `params` - System parameters.
/// * `n0` - Initial population size.
/// * `t` - Time to sample the population size at.
/// * `dt` - Maximal step size for the forward Euler steps.
/// * `rng` - Random number generator to use.
///
/// # Examples
///
/// ```
/// use popfeedback::{Parameters, sample_sde_at_time};
/// use rand::rng;
/// let par = Parameters {a1: 1., a2: 1., b1: 0., b2: 0., I: 500., multiplicity: vec![0.5, 0.5]};
/// sample_sde_at_time(&par, 1000, 10., 1e-3, &mut rng());
///
/// ```
///
pub fn sample_sde_at_time<R: Rng, N: Into<f64>>(
    params: &Parameters,
    n0: N,
    t: f64,
    dt: f64,
    rng: &mut R,
) -> f64 {
    let steps = (t / dt) as u32;
    let rem = t - (steps as f64) * dt;
    let mut n: f64 = n0.into();
    let barnu = params.barnu();
    let barnu2 = params.barnu2();
    let normd = Normal::new(0., f64::sqrt(dt)).unwrap();
    for _ in 0..steps {
        let birth = params.birth(n);
        let death = params.death(n);
        let mu = n * (birth * barnu - death) + params.I;
        let sigma2 = params.I + n * (birth * barnu2 + death);
        let sigma = f64::sqrt(sigma2);
        let dw = normd.sample(rng);
        n += mu * dt + sigma * dw
    }
    if rem > 0. {
        let normd = Normal::new(0., f64::sqrt(rem)).unwrap();
        let birth = params.birth(n);
        let death = params.death(n);
        let mu = n * (birth * barnu - death) + params.I;
        let sigma2 = params.I + n * (birth * barnu2 + death);
        let sigma = f64::sqrt(sigma2);
        let dw = normd.sample(rng);
        n += mu * rem + sigma * dw
    }
    n
}

/// Sample a branching model for a given system to a given time.
///
/// # Arguments
///
/// * `params` - System parameters.
/// * `n0` - Initial population size.
/// * `t` - Time to sample the population size at.
/// * `rng` - Random number generator to use.
///
/// # Examples
///
/// ```
/// use popfeedback::{Parameters, sample_branching_at_time};
/// use rand::rng;
/// let par = Parameters {a1: 1., a2: 1., b1: 0., b2: 0., I: 500., multiplicity: vec![0.5, 0.5]};
/// sample_branching_at_time(&par, 1000, 10., &mut rng());
///
/// ```
///
pub fn sample_branching_at_time<R: Rng>(params: &Parameters, n0: u32, t: f64, rng: &mut R) -> u32 {
    let mut now = 0.0;
    let mut n: i32 = n0 as i32;
    loop {
        let rate = params.rate(n as u32);
        if rate == 0.0 {
            return 0_u32;
        }
        let expd = Exp::new(rate).unwrap();
        let min_time = now + expd.sample(rng);
        if min_time >= t {
            return n as u32;
        }
        // This cannot result in negative values because it decreases by 1 at most and at n=0
        // that's impossible
        n += params.sample(n as u32, rng);
        now = min_time;
    }
}

/// High order function to take sampling function that does one sample at a time and use it to
/// sample at multiple consequtive times, starting at a given initial population.
/// The system parameters are expected to be baked into the sampling function.
///
/// # Arguments
///
/// * n0 - Initial population size. Usually a u32 or the like.
/// * times - A slice of times at which we want to sample the population in.
/// * f - The sampling function that can sample a new population at a future time.
///
/// # Examples
///
/// ```
/// use popfeedback::{Parameters, sample_sde_at_time, sample_at_times};
/// use rand::rng;
/// let par = Parameters {a1: 1., a2: 1., b1: 0., b2: 0., I: 500., multiplicity: vec![0.5, 0.5]};
/// let func = |x: f64, y| sample_sde_at_time(&par, x, y, 1e-4, &mut rng());
/// sample_at_times(1000., &vec![1., 2., 3., 4., 5., 6., 7.], func);
///
/// ```
///
pub fn sample_at_times<F, N1, N2, N3>(n0: N3, times: &[f64], mut f: F) -> Vec<f64>
where
    F: FnMut(N1, f64) -> N2,
    N1: Into<f64> + Copy,
    N2: Into<N1>,
    N3: Into<N1>,
{
    let mut now = 0.;
    let mut n: N1 = n0.into();
    times
        .iter()
        .map(|x| {
            let dt = x - now;
            now = *x;
            n = f(n, dt).into();
            n.into()
        })
        .collect()
}

/// High order function to take sampling function that does one sample at a time and use it to
/// find the first time at which we leave some band of population size.
///
/// # Arguments
///
/// * n0 - Initial population size. Usually a u32 or the like
/// * low - Low band to exit at. Usually a u32 or the like
/// * high - High band to exit at. Usually a u32 or the like.
/// * dt - Time step size
/// * f - The sampling function that can sample a new population at a future time.
///
/// # Examples
///
/// ```
/// use popfeedback::{Parameters, sample_sde_at_time, exit_time};
/// use rand::rng;
/// let par = Parameters {a1: 1., a2: 1., b1: 0., b2: 0., I: 500., multiplicity: vec![0.5, 0.5]};
/// let func = |x: f64, y| sample_sde_at_time(&par, x, y, 1e-4, &mut rng());
/// exit_time(1000., 900., 1100., 1e-3, func);
///
/// ```
pub fn exit_time<F, N1, N2, N3>(n0: N1, low: N3, high: N3, dt: f64, f: F) -> f64
where
    F: FnMut(N1, f64) -> N2,
    N1: Into<f64> + Copy,
    N2: Into<N1>,
    N3: Into<f64>,
{
    exit_time_and_side(n0, low, high, dt, f).0
}

/// Which bound a population path crossed when it left the band.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ExitSide {
    /// The population reached the low bound or went below it.
    Low,
    /// The population reached the high bound or went above it.
    High,
}

impl ExitSide {
    /// A short name for the side, used for output.
    pub fn as_str(&self) -> &'static str {
        match self {
            ExitSide::Low => "low",
            ExitSide::High => "high",
        }
    }
}

/// Like [`exit_time`], but also returns which bound the path crossed.
///
/// If the initial population is already outside the band, the exit time is 0 and the side is the
/// bound it is beyond.
///
/// # Examples
///
/// ```
/// use popfeedback::{Parameters, sample_sde_at_time, exit_time_and_side};
/// use rand::rng;
/// let par = Parameters {a1: 1., a2: 1., b1: 0., b2: 0., I: 500., multiplicity: vec![0.5, 0.5]};
/// let func = |x: f64, y| sample_sde_at_time(&par, x, y, 1e-4, &mut rng());
/// let (time, side) = exit_time_and_side(1000., 900., 1100., 1e-3, func);
///
/// ```
pub fn exit_time_and_side<F, N1, N2, N3>(
    n0: N1,
    low: N3,
    high: N3,
    dt: f64,
    mut f: F,
) -> (f64, ExitSide)
where
    F: FnMut(N1, f64) -> N2,
    N1: Into<f64> + Copy,
    N2: Into<N1>,
    N3: Into<f64>,
{
    let mut now = 0.;
    let mut psize: f64 = n0.into();
    let mut n = n0;
    let high = high.into();
    let low = low.into();
    while low < psize && psize < high {
        n = f(n, dt).into();
        psize = n.into();
        now += dt;
    }
    let side = if psize <= low {
        ExitSide::Low
    } else {
        ExitSide::High
    };
    (now, side)
}

/// Run a sampling function once per seed on the current rayon thread pool.
///
/// Every call of `f` gets its own random number generator, created from its seed and shared with
/// nothing else, so a sample path depends only on its seed. It doesn't depend on the number of
/// threads, on the other seeds, or on the order in which the threads got to it.
/// The results are in the same order as `seeds`.
///
/// To control the number of threads, call this inside [`rayon::ThreadPool::install`] or set up the
/// global thread pool. By default rayon uses all available CPUs.
///
/// # Arguments
///
/// * seeds - One random number generator seed per sample path.
/// * f - The sampling function that creates a single sample path using the given generator.
///
/// # Examples
///
/// ```
/// use popfeedback::{Parameters, sample_sde_at_time, sample_seeds};
/// use rand_chacha::ChaCha20Rng;
/// let par = Parameters {a1: 1., a2: 1., b1: 0., b2: 0., I: 500., multiplicity: vec![0.5, 0.5]};
/// let func = |rng: &mut ChaCha20Rng| sample_sde_at_time(&par, 1000, 10., 1e-3, rng);
/// assert_eq!(sample_seeds(&[1, 2, 3], func), sample_seeds(&[1, 2, 3], func));
///
/// ```
pub fn sample_seeds<T, F>(seeds: &[u64], f: F) -> Vec<T>
where
    T: Send,
    F: Fn(&mut ChaCha20Rng) -> T + Sync,
{
    seeds
        .par_iter()
        .map(|seed| f(&mut ChaCha20Rng::seed_from_u64(*seed)))
        .collect()
}

#[cfg(test)]
mod tests {
    use rand_chacha::rand_core::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    #[test]
    fn zero_population_branching_no_immigration_is_zero_forever() {
        let p = super::Parameters {
            a1: 1.,
            a2: 1.,
            b1: 1.,
            b2: 1.,
            I: 0.,
            multiplicity: vec![1.],
        };
        let pop = super::sample_branching_at_time(&p, 0, 20., &mut rand::rng());
        assert_eq!(pop, 0);
    }

    #[test]
    fn zero_population_sde_no_immigration_is_zero_forever() {
        let p = super::Parameters {
            a1: 1.,
            a2: 1.,
            b1: 1.,
            b2: 1.,
            I: 0.,
            multiplicity: vec![1.],
        };
        let pop = super::sample_sde_at_time(&p, 0, 20., 1e-4, &mut rand::rng());
        assert_eq!(pop, 0.);
    }

    #[test]
    fn sample_size_matches_length_of_times_sde() {
        let p = super::Parameters {
            a1: 1.,
            a2: 1.,
            b1: 1e-8,
            b2: 1e-4,
            I: 400.,
            multiplicity: vec![0.25, 0.75],
        };
        let sde = |x: f64, y| super::sample_sde_at_time(&p, x, y, 1e-4, &mut rand::rng());
        let times = [10., 20., 30., 40., 50.];
        let pop = super::sample_at_times(5000_u32, &times, sde);
        assert_eq!(pop.len(), times.len());
    }

    #[test]
    fn sample_size_matches_length_of_times_branching() {
        let p = super::Parameters {
            a1: 1.,
            a2: 1.,
            b1: 1e-8,
            b2: 1e-4,
            I: 400.,
            multiplicity: vec![0.25, 0.75],
        };
        let branch = |x, y| super::sample_branching_at_time(&p, x, y, &mut rand::rng());
        let times = [10., 20., 30., 40., 50.];
        let pop = super::sample_at_times(5000_u32, &times, branch);
        assert_eq!(pop.len(), times.len());
    }

    #[test]
    fn exit_time_outside_bounds_is_0() {
        let p = super::Parameters {
            a1: 1.,
            a2: 1.,
            b1: 1.,
            b2: 1.,
            I: 0.,
            multiplicity: vec![1.],
        };
        let sde = |x: f64, y: f64| super::sample_sde_at_time(&p, x, y, 1e-4, &mut rand::rng());
        let exit = super::exit_time(4., 20., 100., 1e-3, sde);
        assert_eq!(exit, 0.);
    }

    #[test]
    fn exit_time_in_bounds_positive() {
        let p = super::Parameters {
            a1: 1.,
            a2: 1.,
            b1: 1e-8,
            b2: 1e-4,
            I: 400.,
            multiplicity: vec![0.25, 0.75],
        };
        let sde = |x: f64, y| super::sample_sde_at_time(&p, x, y, 1e-4, &mut rand::rng());
        let exit = super::exit_time(50., 20., 100., 1e-3, sde);
        assert!(exit > 0., "Exit time not positive: {}", exit);
    }

    #[test]
    fn exit_side_matches_starting_side_when_outside_bounds() {
        let stay = |x: f64, _y: f64| x;
        assert_eq!(
            super::exit_time_and_side(4., 20., 100., 1e-3, stay),
            (0., super::ExitSide::Low)
        );
        assert_eq!(
            super::exit_time_and_side(150., 20., 100., 1e-3, stay),
            (0., super::ExitSide::High)
        );
    }

    #[test]
    fn exit_side_follows_path_direction() {
        let up = |x: f64, _y: f64| x + 1.;
        let down = |x: f64, _y: f64| x - 1.;
        assert_eq!(
            super::exit_time_and_side(50., 20., 100., 1., up),
            (50., super::ExitSide::High)
        );
        assert_eq!(
            super::exit_time_and_side(50., 20., 100., 1., down),
            (30., super::ExitSide::Low)
        );
    }

    fn serial_and_on_threads<T, F>(seeds: &[u64], threads: usize, f: F) -> (Vec<T>, Vec<T>)
    where
        T: Send,
        F: Fn(&mut ChaCha20Rng) -> T + Sync,
    {
        let serial = seeds
            .iter()
            .map(|seed| f(&mut ChaCha20Rng::seed_from_u64(*seed)))
            .collect();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        (serial, pool.install(|| super::sample_seeds(seeds, &f)))
    }

    #[test]
    fn sample_seeds_matches_serial_sde() {
        let p = super::Parameters {
            a1: 1.,
            a2: 1.,
            b1: 1e-8,
            b2: 1e-4,
            I: 400.,
            multiplicity: vec![0.25, 0.75],
        };
        let seeds: Vec<u64> = (0..64).collect();
        let (serial, parallel) = serial_and_on_threads(&seeds, 4, |rng: &mut ChaCha20Rng| {
            let sde = |x: f64, y| super::sample_sde_at_time(&p, x, y, 1e-2, rng);
            super::sample_at_times(5000_u32, &[1., 2., 3.], sde)
        });
        assert_eq!(serial, parallel);
    }

    #[test]
    fn sample_seeds_matches_serial_branching() {
        let p = super::Parameters {
            a1: 1.,
            a2: 1.,
            b1: 1e-8,
            b2: 1e-4,
            I: 400.,
            multiplicity: vec![0.25, 0.75],
        };
        let seeds: Vec<u64> = (0..64).collect();
        let (serial, parallel) = serial_and_on_threads(&seeds, 4, |rng: &mut ChaCha20Rng| {
            let branch = |x, y| super::sample_branching_at_time(&p, x, y, rng);
            super::sample_at_times(500_u32, &[0.1, 0.2, 0.3], branch)
        });
        assert_eq!(serial, parallel);
    }

    #[test]
    fn sample_seeds_path_does_not_depend_on_other_seeds() {
        let p = super::Parameters {
            a1: 1.,
            a2: 1.,
            b1: 1e-8,
            b2: 1e-4,
            I: 400.,
            multiplicity: vec![0.25, 0.75],
        };
        let sde = |rng: &mut ChaCha20Rng| super::sample_sde_at_time(&p, 5000, 1., 1e-2, rng);
        let forward: Vec<u64> = (0..64).collect();
        let backward: Vec<u64> = forward.iter().rev().copied().collect();
        let mut reversed = super::sample_seeds(&backward, sde);
        reversed.reverse();
        assert_eq!(super::sample_seeds(&forward, sde), reversed);
        assert_eq!(super::sample_seeds(&[63], sde)[0], reversed[63]);
    }
}
