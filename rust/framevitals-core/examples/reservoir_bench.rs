//! Run with cargo run --release -p framevitals-core --example reservoir_bench
use framevitals_core::sketches::PriorityReservoir;
use std::hint::black_box;
use std::time::Instant;

fn main() {
    for seed in [11, 29, 47] {
        let mut sample = PriorityReservoir::new(256);
        let start = Instant::now();
        for i in 0..1_000_000 {
            sample.observe(black_box(i as f64), seed, i);
        }
        let elapsed = start.elapsed();
        let checksum: f64 = sample.values().iter().sum();
        println!("{seed} {} {checksum}", elapsed.as_nanos());
    }
}
