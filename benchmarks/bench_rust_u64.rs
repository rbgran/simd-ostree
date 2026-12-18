use std::collections::BTreeSet;
use std::hint::black_box;
use std::time::Instant;

fn median5(mut v: [f64; 5]) -> f64 { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[2] }

fn run(n: usize, q: usize) {
    let stride: u64 = 11400714819323198485u64 | 1u64;
    let mut keys = Vec::with_capacity(n);
    for i in 0..n { keys.push(((i as u64).wrapping_mul(stride)) & !1u64); }
    let mut set: BTreeSet<u64> = BTreeSet::new();
    for &k in &keys { set.insert(k); }

    let mut rs: u64 = 0xabcdef9876543210u64 ^ (n as u64);
    let mut qc = Vec::with_capacity(q);
    for i in 0..q {
        rs ^= rs >> 12; rs ^= rs << 25; rs ^= rs >> 27;
        let r = rs.wrapping_mul(2685821657736338717u64);
        let b = keys[(r as usize) % n];
        qc.push(if (i & 1) == 1 { b } else { b | 1u64 });
    }
    let mut live = keys.clone();
    let mut qdel = Vec::with_capacity(q);
    let mut qins = Vec::with_capacity(q);
    let mut seq = n as u64;
    for _ in 0..q {
        rs ^= rs >> 12; rs ^= rs << 25; rs ^= rs >> 27;
        let slot = (rs.wrapping_mul(2685821657736338717u64) as usize) % n;
        qdel.push(live[slot]);
        let nk = (seq.wrapping_mul(stride)) & !1u64;
        seq += 1;
        qins.push(nk);
        live[slot] = nk;
    }

    let mut tc = [0.0; 5];
    let mut tch = [0.0; 5];
    let mut sink = 0u64;
    for tr in 0..5 {
        let t0 = Instant::now();
        let mut acc = 0u64;
        for &k in &qc { acc += set.contains(&k) as u64; }
        tc[tr] = t0.elapsed().as_nanos() as f64 / (q as f64);
        sink ^= acc;
    }
    let ch = q / 5;
    for tr in 0..5 {
        let base = tr * ch;
        let t0 = Instant::now();
        let mut acc = 0u64;
        for i in 0..ch {
            acc += set.remove(&qdel[base + i]) as u64;
            acc += set.insert(qins[base + i]) as u64;
        }
        tch[tr] = t0.elapsed().as_nanos() as f64 / (2.0 * ch as f64);
        sink ^= acc;
    }
    black_box(sink);
    println!("Rust BTreeSet<u64> N={:<7} | contains={:6.1} ns | churn_ins_del={:6.1} ns", n, median5(tc), median5(tch));
}

fn main() {
    run(16_000, 300_000);
    run(256_000, 300_000);
    run(4_000_000, 250_000);
}
