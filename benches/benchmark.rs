use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, Criterion, criterion_group, criterion_main};
use nalgebra::{DVector, SVector};
use num_dual::*;
use num_traits::{One, Zero};
use std::hint::black_box;

trait HelmholtzEnergy<const N: usize> {
    fn helmholtz_energy<T: DualNum<Primitive = f64>>(
        &self,
        temperature: T,
        volume: T,
        moles: SVector<T, N>,
    ) -> T;
}

struct HSContribution<const N: usize> {
    m: SVector<f64, N>,
    sigma: SVector<f64, N>,
    epsilon_k: SVector<f64, N>,
}

impl<const N: usize> HelmholtzEnergy<N> for HSContribution<N> {
    fn helmholtz_energy<T: DualNum<Primitive = f64>>(
        &self,
        temperature: T,
        volume: T,
        moles: SVector<T, N>,
    ) -> T {
        let vi = volume.recip();
        let density = moles * vi;
        let ti = temperature.recip() * -3.0;
        let d = self.epsilon_k.zip_map(&self.sigma, |e, s| {
            -((ti.clone() * e).exp() * 0.12 - 1.0) * s
        });
        let mut zeta: [T; 4] = [T::zero(), T::zero(), T::zero(), T::zero()];
        let mut m_rho: T = T::zero();
        for i in 0..N {
            for (k, z) in zeta.iter_mut().enumerate() {
                *z += density[i].clone()
                    * d[i].powi(k as i32)
                    * (std::f64::consts::PI / 6.0 * self.m[i]);
            }
            m_rho += density[i].clone() * self.m[i];
        }
        let frac_1mz3 = -(zeta[3].clone() - 1.0).recip();
        let frac_z3 = zeta[3].recip();
        volume
            * m_rho
            * zeta[0].recip()
            * (zeta[1].clone() * &zeta[2] * &frac_z3 * 3.0
                + zeta[2].powi(3) * frac_1mz3.powi(2) * &frac_z3
                + (zeta[2].powi(3) * frac_z3.powi(2) - &zeta[0]) * (-zeta[3].clone()).ln_1p())
    }
}

fn bench<T: DualNum<Primitive = f64>>(one: T) -> T {
    let temperature = one.clone() * 300.0;
    let volume = one.clone() * 1.0;
    let moles = SVector::from([one.clone() * 0.001, one * 0.005]);
    let hs = HSContribution {
        m: SVector::from([1.0, 2.5]),
        sigma: SVector::from([3.2, 3.5]),
        epsilon_k: SVector::from([150., 220.]),
    };
    hs.helmholtz_energy(temperature, volume, moles)
}

fn bench_type<T: DualNum<Primitive = f64>>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    one: T,
) {
    // black_box the input, otherwise the compiler evaluates the entire
    // function at compile time for statically sized types
    group.bench_function(name, |b| {
        b.iter(|| black_box(bench(black_box(one.clone()))))
    });
}

fn criterion_benchmark(c: &mut Criterion) {
    let mut group = c.benchmark_group("Hard sphere contribution");
    bench_type(&mut group, "f64", 1.0);
    bench_type(&mut group, "Dual64", Dual64::new(1.0, 1.0));
    bench_type(
        &mut group,
        "DualVec64<2>",
        DualSVec64::<2>::new(1.0, Derivative::some(SVector::from([1.0, 1.0]))),
    );
    bench_type(
        &mut group,
        "DualVec64<3>",
        DualSVec64::<3>::new(1.0, Derivative::some(SVector::from([1.0, 1.0, 1.0]))),
    );
    bench_type(
        &mut group,
        "DualDVec64",
        DualDVec64::new(1.0, Derivative::some(DVector::from_element(3, 1.0))),
    );
    bench_type(&mut group, "Dual2_64", Dual2_64::new(1.0, 1.0, 0.0));
    bench_type(
        &mut group,
        "HyperDual64",
        HyperDual64::new(1.0, 1.0, 1.0, 0.0),
    );
    bench_type(
        &mut group,
        "HyperDualVec64<2,2>",
        HyperDualSVec64::<2, 2>::new(
            1.0,
            Derivative::some(SVector::from([1.0, 1.0])),
            Derivative::some(SVector::from([1.0, 1.0]).transpose()),
            Derivative::none(),
        ),
    );
    bench_type(&mut group, "Dual3_64", Dual3_64::new(1.0, 1.0, 0.0, 0.0));
    group.finish();

    let mut group = c.benchmark_group("Recursive numbers");
    let d = Dual64::new(1.0, 1.0);
    bench_type(
        &mut group,
        "HyperDual<Dual64>",
        HyperDual::new(d, Dual64::one(), Dual64::one(), Dual64::zero()),
    );
    bench_type(
        &mut group,
        "Dual3<Dual64>",
        Dual3::new(d, Dual64::one(), Dual64::zero(), Dual64::zero()),
    );
    group.finish();
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
